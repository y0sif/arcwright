"""Upload processed datasets to HuggingFace Hub.

Usage:
    uv run python scripts/evaluate/upload_to_hub.py --all
    uv run python scripts/evaluate/upload_to_hub.py --crate leptos
    uv run python scripts/evaluate/upload_to_hub.py --crate axum
    uv run python scripts/evaluate/upload_to_hub.py --crate rig
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from datasets import DatasetDict, load_dataset

CRATES = {
    "leptos": "y0sif/Arcwright-Leptos",
    "axum": "y0sif/Arcwright-Axum",
    "rig": "y0sif/Arcwright-Rig",
}

# Load .env for HF_TOKEN
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


def upload_crate_dataset(crate: str, repo_id: str, base_dir: Path) -> None:
    """Upload a crate's validated dataset to HuggingFace Hub."""
    processed_dir = base_dir / "datasets" / crate / "processed"

    # Prefer validated file, fall back to raw train
    train_path = processed_dir / "train_validated.jsonl"
    if not train_path.exists():
        train_path = processed_dir / "train.jsonl"
    if not train_path.exists():
        print(f"No training data found for {crate}")
        return

    print(f"\n{'='*50}")
    print(f"Uploading {crate} from {train_path.name}...")
    dataset = load_dataset("json", data_files=str(train_path), split="train")

    # 90/10 train/test split
    split = dataset.train_test_split(test_size=0.1, seed=42)
    dataset_dict = DatasetDict({"train": split["train"], "test": split["test"]})

    print(f"  Train: {len(split['train'])} examples")
    print(f"  Test:  {len(split['test'])} examples")

    print(f"  Pushing to {repo_id}...")
    dataset_dict.push_to_hub(
        repo_id,
        private=False,
        commit_message=f"Upload Arcwright-{crate.capitalize()} dataset",
    )

    print(f"  Done: https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Upload datasets to HuggingFace Hub")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"])
    parser.add_argument("--all", action="store_true", help="Upload all three crates")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    if not args.all and not args.crate:
        parser.error("Specify --crate or --all")

    crates = CRATES if args.all else {args.crate: CRATES[args.crate]}

    for crate, repo_id in crates.items():
        upload_crate_dataset(crate, repo_id, args.base_dir)

    print("\nAll uploads complete!")


if __name__ == "__main__":
    main()
