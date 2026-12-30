"""Tokenize WikiText-2 test split with Qwen2.5-7B-Instruct and build sliding windows."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version

from huggingface_hub import HfApi
from transformers import AutoTokenizer

from common import (
    DATASET_CONFIG,
    DATASET_REPO,
    DATASET_SPLIT,
    MAX_LENGTH,
    ORIGINAL_JSONL_PATH,
    PREPARE_METADATA_PATH,
    QWEN_DIR,
    STRIDE,
    TEST_TEXT_PATH,
    TEST_WINDOWS_PATH,
    TOKENIZER_ID,
    load_jsonl,
    reconstruct_text,
    sha256_text,
    write_json,
)


def get_tokenizer_revision(repo_id: str) -> str | None:
    """Fetch the Hugging Face commit SHA for the tokenizer repository if available."""
    try:
        info = HfApi().model_info(repo_id)
        return getattr(info, "sha", None)
    except Exception:
        return None


def build_windows(token_ids: list[int], max_length: int, stride: int) -> list[dict]:
    """Create overlapping evaluation windows with exact, non-overlapping target coverage."""
    total_tokens = len(token_ids)
    if total_tokens < 2:
        raise ValueError(
            f"Token stream must have at least 2 tokens to score next-token prediction; got {total_tokens}."
        )
    if stride <= 0 or stride >= max_length:
        raise ValueError(f"Expected 0 < stride < max_length; got stride={stride}, max_length={max_length}.")

    windows: list[dict] = []
    window_id = 0
    start = 0
    prev_end = 0

    while True:
        end = min(total_tokens, start + max_length)
        window_ids = token_ids[start:end]

        if window_id == 0:
            # First token has no preceding context.
            score_start = 1
        else:
            # Score only tokens after the actual previous window end.
            score_start = prev_end - start

        if score_start < 1:
            raise RuntimeError(
                f"Window {window_id} has invalid score_start={score_start} (must be >= 1 for context)."
            )
        if score_start >= len(window_ids):
            raise RuntimeError(
                f"Window {window_id} has score_start={score_start} >= window length {len(window_ids)}."
            )

        scored_tokens = len(window_ids) - score_start
        windows.append(
            {
                "window_id": window_id,
                "start_token": start,
                "end_token": end,
                "input_ids": window_ids,
                "score_start": score_start,
                "scored_tokens": scored_tokens,
            }
        )

        prev_end = end
        if end >= total_tokens:
            break

        start = start + stride
        window_id += 1

    total_scored = sum(w["scored_tokens"] for w in windows)
    expected_scored = total_tokens - 1
    if total_scored != expected_scored:
        raise RuntimeError(
            f"Coverage mismatch: total scored_tokens={total_scored}, expected={expected_scored}."
        )

    return windows


def main() -> int:
    if not ORIGINAL_JSONL_PATH.exists():
        raise FileNotFoundError(f"Original dataset file not found: {ORIGINAL_JSONL_PATH}")

    records = load_jsonl(ORIGINAL_JSONL_PATH)
    reconstructed = reconstruct_text(records)
    text_sha256 = sha256_text(reconstructed)

    QWEN_DIR.mkdir(parents=True, exist_ok=True)
    with TEST_TEXT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        f.write(reconstructed)

    print(f"Loading tokenizer '{TOKENIZER_ID}' (tokenizer files only, no model weights)...")
    tokenizer_revision = get_tokenizer_revision(TOKENIZER_ID)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=tokenizer_revision)

    encoded = tokenizer(reconstructed, add_special_tokens=False)
    token_ids: list[int] = encoded["input_ids"]
    total_tokens = len(token_ids)
    print(f"Tokenized text into {total_tokens} tokens (add_special_tokens=False).")

    windows = build_windows(token_ids, max_length=MAX_LENGTH, stride=STRIDE)
    total_scored = sum(w["scored_tokens"] for w in windows)

    with TEST_WINDOWS_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for w in windows:
            f.write(json.dumps(w) + "\n")

    metadata = {
        "dataset_repository": DATASET_REPO,
        "configuration": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "tokenizer_id": TOKENIZER_ID,
        "tokenizer_revision": tokenizer_revision,
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": tokenizer.vocab_size,
        "add_special_tokens": False,
        "max_length": MAX_LENGTH,
        "stride": STRIDE,
        "record_count": len(records),
        "reconstructed_text_characters": len(reconstructed),
        "reconstructed_text_sha256": text_sha256,
        "total_token_count": total_tokens,
        "num_windows": len(windows),
        "total_scored_tokens": total_scored,
        "expected_scored_tokens": total_tokens - 1,
        "prepared_date_utc": datetime.now(timezone.utc).isoformat(),
        "library_versions": {
            "python": sys.version.split()[0],
            "transformers": pkg_version("transformers"),
            "huggingface_hub": pkg_version("huggingface_hub"),
        },
    }
    write_json(PREPARE_METADATA_PATH, metadata)

    print(f"Saved reconstructed text to {TEST_TEXT_PATH}")
    print(f"Saved {len(windows)} windows ({total_scored} scored target tokens) to {TEST_WINDOWS_PATH}")
    print(f"Saved preparation metadata to {PREPARE_METADATA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
