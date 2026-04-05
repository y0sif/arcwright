"""Clone target Rust crate repositories and extract source files.

Usage:
    uv run python scripts/collect/clone_repos.py --crate leptos
    uv run python scripts/collect/clone_repos.py --crate axum
    uv run python scripts/collect/clone_repos.py --crate rig
    uv run python scripts/collect/clone_repos.py --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from git import Repo
from tqdm import tqdm

# Target repositories for each crate
CRATE_REPOS: dict[str, list[dict[str, str]]] = {
    "leptos": [
        {
            "url": "https://github.com/leptos-rs/leptos.git",
            "description": "Core Leptos framework",
        },
        {
            "url": "https://github.com/leptos-rs/book.git",
            "description": "Leptos Book (documentation)",
        },
    ],
    "axum": [
        {
            "url": "https://github.com/tokio-rs/axum.git",
            "description": "Core Axum framework",
        },
        {
            "url": "https://github.com/tokio-rs/website.git",
            "description": "Tokio website (includes Axum tutorials)",
        },
    ],
    "rig": [
        {
            "url": "https://github.com/0xPlaygrounds/rig.git",
            "description": "Rig AI framework for Rust",
        },
    ],
}

# File extensions to extract
RUST_EXTENSIONS = {".rs"}
DOC_EXTENSIONS = {".md", ".mdx"}

# Directories to skip
SKIP_DIRS = {
    ".git",
    "target",
    "node_modules",
    ".github",
    "benches",
    "fuzz",
}


def clone_repo(url: str, dest: Path) -> Repo:
    """Clone a repository to the destination path."""
    if dest.exists():
        print(f"  Repository already exists at {dest}, pulling latest...")
        repo = Repo(dest)
        repo.remotes.origin.pull()
        return repo
    print(f"  Cloning {url}...")
    return Repo.clone_from(url, dest, depth=1)


def extract_files(repo_path: Path, output_dir: Path, extensions: set[str]) -> list[dict]:
    """Extract files with given extensions from a repository."""
    files = []
    for file_path in repo_path.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix not in extensions:
            continue
        if any(skip in file_path.parts for skip in SKIP_DIRS):
            continue

        relative_path = file_path.relative_to(repo_path)
        content = file_path.read_text(encoding="utf-8", errors="replace")

        if not content.strip():
            continue

        files.append(
            {
                "path": str(relative_path),
                "content": content,
                "repo": repo_path.name,
                "extension": file_path.suffix,
                "lines": content.count("\n") + 1,
            }
        )

    return files


def collect_crate(crate_name: str, base_dir: Path) -> None:
    """Collect all source files for a crate."""
    repos = CRATE_REPOS.get(crate_name)
    if not repos:
        print(f"Unknown crate: {crate_name}")
        return

    raw_dir = base_dir / "datasets" / crate_name / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clone_dir = raw_dir / "repos"
    clone_dir.mkdir(exist_ok=True)

    all_rust_files = []
    all_doc_files = []

    for repo_info in tqdm(repos, desc=f"Collecting {crate_name}"):
        url = repo_info["url"]
        repo_name = url.split("/")[-1].replace(".git", "")
        repo_path = clone_dir / repo_name

        clone_repo(url, repo_path)

        rust_files = extract_files(repo_path, raw_dir, RUST_EXTENSIONS)
        doc_files = extract_files(repo_path, raw_dir, DOC_EXTENSIONS)

        all_rust_files.extend(rust_files)
        all_doc_files.extend(doc_files)

        print(f"  {repo_name}: {len(rust_files)} Rust files, {len(doc_files)} doc files")

    # Save extracted files as JSONL
    rust_output = raw_dir / "rust_files.jsonl"
    with open(rust_output, "w") as f:
        for entry in all_rust_files:
            f.write(json.dumps(entry) + "\n")

    doc_output = raw_dir / "doc_files.jsonl"
    with open(doc_output, "w") as f:
        for entry in all_doc_files:
            f.write(json.dumps(entry) + "\n")

    total_rust_lines = sum(f["lines"] for f in all_rust_files)
    total_doc_lines = sum(f["lines"] for f in all_doc_files)

    print(f"\n{crate_name} collection complete:")
    print(f"  Rust files: {len(all_rust_files)} ({total_rust_lines:,} lines)")
    print(f"  Doc files:  {len(all_doc_files)} ({total_doc_lines:,} lines)")
    print(f"  Output: {raw_dir}")


def main():
    parser = argparse.ArgumentParser(description="Clone and collect Rust crate source files")
    parser.add_argument("--crate", choices=list(CRATE_REPOS.keys()), help="Crate to collect")
    parser.add_argument("--all", action="store_true", help="Collect all crates")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
        help="Project base directory",
    )
    args = parser.parse_args()

    if args.all:
        for crate_name in CRATE_REPOS:
            collect_crate(crate_name, args.base_dir)
    elif args.crate:
        collect_crate(args.crate, args.base_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
