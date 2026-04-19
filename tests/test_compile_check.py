"""Tests for Rust compilation verification."""

from scripts.evaluate.compile_check import (
    categorize_error,
    classify_snippet,
    extract_code_blocks,
    wrap_snippet,
)

# ── extract_code_blocks ──────────────────────────────────────────────────


def test_extract_rust_fenced():
    content = """Here's some code:

```rust
use axum::Router;

fn main() {
    let app = Router::new();
}
```

And some explanation.
"""
    blocks = extract_code_blocks(content)
    assert len(blocks) == 1
    assert "Router" in blocks[0]


def test_extract_untagged_fenced():
    content = """```
use axum::Router;

fn main() {
    let app = Router::new();
}
```"""
    blocks = extract_code_blocks(content)
    assert len(blocks) == 1


def test_extract_multiple_blocks():
    content = """Before:

```rust
struct OldApi {
    field: String,
    count: usize,
}
```

After:

```rust
struct NewApi {
    field: String,
    count: usize,
    extra: bool,
}
```
"""
    blocks = extract_code_blocks(content)
    assert len(blocks) == 2


def test_extract_skips_short_blocks():
    content = """```rust
let x = 5;
```"""
    blocks = extract_code_blocks(content)
    assert len(blocks) == 0  # too short (< 20 chars)


def test_extract_no_blocks():
    content = "This is just plain text with no code blocks."
    blocks = extract_code_blocks(content)
    assert len(blocks) == 0


# ── classify_snippet ──────────────────────────────────────────────────────


def test_classify_full_program():
    code = """use axum::Router;

fn main() {
    let app = Router::new();
}"""
    assert classify_snippet(code) == "full_program"


def test_classify_needs_async_main():
    code = """use axum::{Router, routing::get};

async fn handler() -> &'static str {
    "hello"
}

let app = Router::new().route("/", get(handler));"""
    assert classify_snippet(code) == "needs_async_main"


def test_classify_needs_main():
    code = """use axum::Router;

fn create_router() -> Router {
    Router::new()
}"""
    assert classify_snippet(code) == "needs_main"


def test_classify_fragment():
    code = """let x = Router::new().route("/", get(handler));"""
    assert classify_snippet(code) == "fragment"


def test_classify_await_needs_async():
    code = """struct AppState { db: Pool }

async fn get_user(State(state): State<AppState>) -> String {
    state.db.get().await.unwrap()
}"""
    assert classify_snippet(code) == "needs_async_main"


# ── wrap_snippet ──────────────────────────────────────────────────────────


def test_wrap_full_program():
    code = 'fn main() { println!("hello"); }'
    wrapped = wrap_snippet(code, "full_program", "axum")
    assert "#![allow(" in wrapped
    assert "fn main()" in wrapped
    assert "use axum" in wrapped


def test_wrap_needs_main():
    code = "fn helper() -> i32 { 42 }"
    wrapped = wrap_snippet(code, "needs_main", "axum")
    assert "fn main()" in wrapped
    assert "fn helper()" in wrapped
    assert "fn main() {" in wrapped
    assert "{{" not in wrapped


def test_wrap_needs_async_main():
    code = 'async fn handler() -> String { "ok".into() }'
    wrapped = wrap_snippet(code, "needs_async_main", "axum")
    assert "#[tokio::main]" in wrapped
    assert "async fn main()" in wrapped
    assert "async fn main() {" in wrapped
    assert "{{" not in wrapped


def test_wrap_fragment():
    code = "let x = 42;"
    wrapped = wrap_snippet(code, "fragment", "leptos")
    assert "fn main()" in wrapped
    assert "let x = 42;" in wrapped
    assert "use leptos" in wrapped
    assert "fn main() {" in wrapped
    assert "{{" not in wrapped


# ── categorize_error ──────────────────────────────────────────────────────


def test_categorize_unresolved():
    assert categorize_error("error[E0433]: failed to resolve: use of undeclared crate") == (
        "unresolved_import"
    )


def test_categorize_type_not_found():
    assert categorize_error("error[E0412]: cannot find type `Foo`") == "type_not_found"


def test_categorize_type_mismatch():
    assert categorize_error("error[E0308]: mismatched types") == "type_mismatch"


def test_categorize_method_not_found():
    assert categorize_error("error[E0599]: no method named `foo`") == "method_not_found"


def test_categorize_timeout():
    assert categorize_error("timeout") == "timeout"


def test_categorize_none():
    assert categorize_error(None) == "unknown"


def test_categorize_other():
    assert categorize_error("some random error") == "other"
