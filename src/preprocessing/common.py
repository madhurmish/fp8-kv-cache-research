"""Shared constants and helpers for WikiText-2 preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets" / "wikitext"
ORIGINAL_JSONL_PATH = DATASETS_DIR / "test_original.jsonl"
DOWNLOAD_METADATA_PATH = DATASETS_DIR / "download_metadata.json"

QWEN_DIR = DATASETS_DIR / "qwen2.5-7b"
TEST_TEXT_PATH = QWEN_DIR / "test_text.txt"
TEST_WINDOWS_PATH = QWEN_DIR / "test_windows.jsonl"
PREPARE_METADATA_PATH = QWEN_DIR / "metadata.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "wikitext"
AUDIT_REPORT_PATH = RESULTS_DIR / "audit_report.json"
VERIFICATION_REPORT_PATH = RESULTS_DIR / "verification_report.json"

DATASET_REPO = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT = "test"
TOKENIZER_ID = "Qwen/Qwen2.5-7B-Instruct"
MAX_LENGTH = 4096
STRIDE = 2048


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.rstrip("\r\n")
            if not stripped:
                raise ValueError(f"Unexpected blank line in JSONL at line {line_num}: {path}")
            records.append(json.loads(stripped))
    return records


def reconstruct_text(records: list[dict[str, Any]]) -> str:
    """Reconstruct continuous text in original record order, preserving line boundaries."""
    return "\n".join(record["text"] for record in records)


def sha256_text(text: str) -> str:
    """Return the hexadecimal SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a dictionary as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
