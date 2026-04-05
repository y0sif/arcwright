"""Upload processed datasets to HuggingFace Hub.

Usage:
    uv run python scripts/evaluate/upload_to_hub.py --crate leptos --repo y0sif/OxideCoder-Leptos
    uv run python scripts/evaluate/upload_to_hub.py --crate axum --repo y0sif/OxideCoder-Axum
    uv run python scripts/evaluate/upload_to_hub.py --crate rig --repo y0sif/OxideCoder-Rig
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import DatasetDict, load_dataset


def upload_crate_dataset(crate: str, repo_id: str, base_dir: Path) -> None:
    """Upload a crate's dataset to HuggingFace Hub."""
    processed_dir = base_dir / "datasets" / crate / "processed"
    train_path = processed_dir / "train.jsonl"

    if not train_path.exists():
        print(f"No training data found at {train_path}")
        return

    print(f"Loading dataset from {train_path}...")
    dataset = load_dataset("json", data_files=str(train_path), split="train")

    # Create train/test split (90/10)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    dataset_dict = DatasetDict({"train": split["train"], "test": split["test"]})

    print(f"  Train: {len(split['train'])} examples")
    print(f"  Test:  {len(split['test'])} examples")

    print(f"Uploading to {repo_id}...")
    dataset_dict.push_to_hub(
        repo_id,
        private=False,
        commit_message=f"Upload OxideCoder-{crate.capitalize()} dataset",
    )

    print(f"Dataset uploaded to https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Upload datasets to HuggingFace Hub")
    parser.add_argument("--crate", choices=["leptos", "axum", "rig"], required=True)
    parser.add_argument(
        "--repo", required=True, help="HuggingFace repo ID (e.g. y0sif/OxideCoder-Leptos)"
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent,
    )
    args = parser.parse_args()

    upload_crate_dataset(args.crate, args.repo, args.base_dir)


if __name__ == "__main__":
    main()
