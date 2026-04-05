"""Parse Rust source files into meaningful code chunks using tree-sitter.

Extracts functions, impl blocks, struct/enum definitions, and trait definitions
as individual chunks suitable for instruction generation.

Usage:
    uv run python scripts/collect/chunk_code.py --crate leptos
    uv run python scripts/collect/chunk_code.py --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

try:
    import tree_sitter_rust as ts_rust
    from tree_sitter import Language, Parser

    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

# Node types we want to extract as chunks
CHUNK_TYPES = {
    "function_item",
    "impl_item",
    "struct_item",
    "enum_item",
    "trait_item",
    "type_item",
    "const_item",
    "static_item",
    "macro_definition",
}

# Minimum lines for a chunk to be useful
MIN_CHUNK_LINES = 5
MAX_CHUNK_LINES = 200


def create_parser() -> Parser | None:
    """Create a tree-sitter parser for Rust."""
    if not TREE_SITTER_AVAILABLE:
        return None
    rust_language = Language(ts_rust.language())
    parser = Parser(rust_language)
    return parser


def extract_chunks_treesitter(content: str, parser: Parser) -> list[dict]:
    """Extract code chunks from Rust source using tree-sitter."""
    tree = parser.parse(content.encode())
    chunks = []

    def visit_node(node):
        if node.type in CHUNK_TYPES:
            start_line = node.start_point[0]
            end_line = node.end_point[0]
            line_count = end_line - start_line + 1

            if MIN_CHUNK_LINES <= line_count <= MAX_CHUNK_LINES:
                chunk_text = content.encode()[node.start_byte : node.end_byte].decode()

                # Try to get the name
                name = None
                for child in node.children:
                    if child.type in ("identifier", "type_identifier"):
                        name = content.encode()[child.start_byte : child.end_byte].decode()
                        break

                chunks.append(
                    {
                        "code": chunk_text,
                        "type": node.type,
                        "name": name,
                        "start_line": start_line,
                        "end_line": end_line,
                        "lines": line_count,
                    }
                )
        for child in node.children:
            visit_node(child)

    visit_node(tree.root_node)
    return chunks


def extract_chunks_simple(content: str) -> list[dict]:
    """Fallback: extract chunks using simple heuristics (no tree-sitter)."""
    chunks = []
    lines = content.split("\n")
    current_chunk = []
    current_type = None
    current_name = None
    brace_depth = 0
    start_line = 0

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Detect chunk starts
        if brace_depth == 0 and current_chunk == []:
            for keyword, chunk_type in [
                ("pub fn ", "function_item"),
                ("fn ", "function_item"),
                ("pub async fn ", "function_item"),
                ("async fn ", "function_item"),
                ("impl ", "impl_item"),
                ("pub struct ", "struct_item"),
                ("struct ", "struct_item"),
                ("pub enum ", "enum_item"),
                ("enum ", "enum_item"),
                ("pub trait ", "trait_item"),
                ("trait ", "trait_item"),
            ]:
                if stripped.startswith(keyword):
                    current_type = chunk_type
                    start_line = i
                    # Extract name
                    rest = stripped[len(keyword) :].split("(")[0].split("<")[0].split("{")[0]
                    current_name = rest.strip().split()[0] if rest.strip() else None
                    break

        if current_type is not None or brace_depth > 0:
            current_chunk.append(line)
            brace_depth += line.count("{") - line.count("}")

            if brace_depth <= 0 and current_chunk:
                chunk_text = "\n".join(current_chunk)
                line_count = len(current_chunk)

                if MIN_CHUNK_LINES <= line_count <= MAX_CHUNK_LINES:
                    chunks.append(
                        {
                            "code": chunk_text,
                            "type": current_type or "unknown",
                            "name": current_name,
                            "start_line": start_line,
                            "end_line": i,
                            "lines": line_count,
                        }
                    )

                current_chunk = []
                current_type = None
                current_name = None
                brace_depth = 0

    return chunks


def chunk_crate(crate_name: str, base_dir: Path) -> None:
    """Process all Rust files for a crate and extract chunks."""
    raw_dir = base_dir / "datasets" / crate_name / "raw"
    rust_files_path = raw_dir / "rust_files.jsonl"

    if not rust_files_path.exists():
        print(f"No collected files found for {crate_name}. Run clone_repos.py first.")
        return

    parser = create_parser()
    if parser:
        print(f"Using tree-sitter parser for {crate_name}")
    else:
        print(f"tree-sitter not available, using simple heuristic parser for {crate_name}")

    all_chunks = []

    with open(rust_files_path) as f:
        rust_files = [json.loads(line) for line in f]

    for file_entry in tqdm(rust_files, desc=f"Chunking {crate_name}"):
        content = file_entry["content"]

        if parser:
            chunks = extract_chunks_treesitter(content, parser)
        else:
            chunks = extract_chunks_simple(content)

        for chunk in chunks:
            chunk["source_file"] = file_entry["path"]
            chunk["source_repo"] = file_entry["repo"]
            chunk["crate"] = crate_name

        all_chunks.extend(chunks)

    # Save chunks
    output_path = raw_dir / "chunks.jsonl"
    with open(output_path, "w") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk) + "\n")

    # Print statistics
    type_counts = {}
    for chunk in all_chunks:
        t = chunk["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    print(f"\n{crate_name} chunking complete:")
    print(f"  Total chunks: {len(all_chunks)}")
    for chunk_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {chunk_type}: {count}")
    print(f"  Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Chunk Rust source files for instruction gen")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"], help="Crate to chunk")
    parser.add_argument("--all", action="store_true", help="Chunk all crates")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    if args.all:
        for crate_name in ["leptos", "axum", "rig"]:
            chunk_crate(crate_name, args.base_dir)
    elif args.crate:
        chunk_crate(args.crate, args.base_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
