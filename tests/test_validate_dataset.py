"""Tests for dataset validation logic."""

import json
import tempfile
from pathlib import Path

from scripts.evaluate.validate_dataset import validate_chatml_entry, validate_file


def test_valid_entry():
    entry = {
        "messages": [
            {"role": "system", "content": "You are a Rust expert."},
            {"role": "user", "content": "How do I use Axum?"},
            {"role": "assistant", "content": "Here's how to use Axum..."},
        ]
    }
    errors = validate_chatml_entry(entry, 1, "test.jsonl")
    assert errors == []


def test_missing_messages():
    entry = {"text": "some text"}
    errors = validate_chatml_entry(entry, 1, "test.jsonl")
    assert len(errors) == 1
    assert "Missing 'messages'" in errors[0]


def test_missing_user_role():
    entry = {
        "messages": [
            {"role": "system", "content": "System prompt"},
            {"role": "assistant", "content": "Response"},
        ]
    }
    errors = validate_chatml_entry(entry, 1, "test.jsonl")
    assert any("Missing 'user'" in e for e in errors)


def test_missing_assistant_role():
    entry = {
        "messages": [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Question"},
        ]
    }
    errors = validate_chatml_entry(entry, 1, "test.jsonl")
    assert any("Missing 'assistant'" in e for e in errors)


def test_empty_content():
    entry = {
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "   "},
        ]
    }
    errors = validate_chatml_entry(entry, 1, "test.jsonl")
    assert any("empty content" in e for e in errors)


def test_validate_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        valid = {
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "A"},
            ]
        }
        f.write(json.dumps(valid) + "\n")
        f.write(json.dumps(valid) + "\n")
        f.flush()

        total, valid_count, errors = validate_file(Path(f.name))
        assert total == 2
        assert valid_count == 2
        assert errors == []
