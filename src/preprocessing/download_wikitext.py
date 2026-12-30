"""Download the original WikiText-2 (wikitext-2-raw-v1) dataset from Hugging Face."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version

import datasets
import huggingface_hub

from common import (
    DATASET_CONFIG,
    DATASET_REPO,
    DATASET_SPLIT,
    DATASETS_DIR,
    DOWNLOAD_METADATA_PATH,
    ORIGINAL_JSONL_PATH,
    write_json,
)


def main() -> int:
    print(f"Downloading dataset '{DATASET_REPO}' (config='{DATASET_CONFIG}')...")
    dataset_dict = datasets.load_dataset(DATASET_REPO, DATASET_CONFIG)

    available_splits = {split_name: len(ds) for split_name, ds in dataset_dict.items()}
    print(f"Available splits and record counts: {available_splits}")

    if DATASET_SPLIT not in dataset_dict:
        raise KeyError(
            f"Expected split '{DATASET_SPLIT}' not found. Available splits: {list(dataset_dict.keys())}"
        )

    test_split = dataset_dict[DATASET_SPLIT]
    record_count = len(test_split)
    if record_count == 0:
        raise ValueError("Downloaded test split is empty (0 records).")

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    with ORIGINAL_JSONL_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for record in test_split:
            # Save the exact original record without stripping, deleting, or modifying text.
            f.write(json.dumps({"text": record["text"]}, ensure_ascii=False) + "\n")

    features_info = {name: str(feat) for name, feat in test_split.features.items()}
    metadata = {
        "dataset_repository": DATASET_REPO,
        "configuration": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "record_count": record_count,
        "all_splits_record_counts": available_splits,
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_features": features_info,
        "library_versions": {
            "python": sys.version.split()[0],
            "datasets": pkg_version("datasets"),
            "huggingface_hub": pkg_version("huggingface_hub"),
        },
        "output_file": str(ORIGINAL_JSONL_PATH.relative_to(DATASETS_DIR.parents[1])).replace("\\", "/"),
    }
    write_json(DOWNLOAD_METADATA_PATH, metadata)

    print(f"Saved {record_count} original '{DATASET_SPLIT}' records to {ORIGINAL_JSONL_PATH}")
    print(f"Saved download metadata to {DOWNLOAD_METADATA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
