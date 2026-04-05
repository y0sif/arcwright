# Contributing to OxideCoder

Thank you for your interest in contributing to OxideCoder! This project aims to build high-quality, open-source instruction datasets and fine-tuned models for modern Rust development.

## How to Contribute

### Dataset Contributions

The most impactful way to contribute is improving our datasets:

1. **Add instruction pairs**: Create high-quality instruction-response pairs for Leptos, Axum, or Rig
2. **Fix existing pairs**: If you spot incorrect code, outdated API usage, or low-quality examples, open an issue or PR
3. **Validate code**: Help verify that generated code compiles and runs correctly
4. **Suggest new categories**: Propose new types of instruction pairs that would be valuable

### Dataset Format

All instruction pairs use ChatML format in JSONL files:

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert Rust programmer..."},
    {"role": "user", "content": "How do I create a reactive signal in Leptos?"},
    {"role": "assistant", "content": "In Leptos, you create a reactive signal using..."}
  ]
}
```

### Code Contributions

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Make your changes
4. Run checks: `uv run ruff check . && uv run ruff format --check . && uv run pytest`
5. Commit with conventional prefixes: `feat:`, `fix:`, `chore:`, `docs:`, `data:`
6. Open a pull request

### Development Setup

```bash
git clone https://github.com/y0sif/OxideCoder.git
cd OxideCoder
uv sync --extra dev --extra collect --extra generate
```

## Code Style

- Python 3.10+
- Ruff for linting and formatting (config in `pyproject.toml`)
- Line length: 100 characters
- Type hints encouraged but not required

## Quality Standards

For dataset contributions:
- Code in responses must be syntactically valid Rust
- API usage must match the current stable version of the crate
- Explanations should be clear and technically accurate
- No placeholder or incomplete code (every example should work)

## Reporting Issues

Use the GitHub issue templates:
- **Bug report**: For issues with scripts, notebooks, or dataset errors
- **Feature request**: For new capabilities or dataset improvements
- **Dataset quality**: For incorrect or low-quality instruction pairs

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.
