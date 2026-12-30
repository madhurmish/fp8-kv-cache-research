"""Run the complete WikiText-2 download, audit, preparation, and verification pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from common import (
    AUDIT_REPORT_PATH,
    PREPARE_METADATA_PATH,
    VERIFICATION_REPORT_PATH,
)

STAGES = [
    ("1. Download WikiText-2", "download_wikitext.py"),
    ("2. Audit original dataset", "audit_wikitext.py"),
    ("3. Tokenize & prepare windows", "prepare_wikitext.py"),
    ("4. Verify prepared dataset", "verify_wikitext.py"),
]


def main() -> int:
    script_dir = Path(__file__).resolve().parent

    for label, script_name in STAGES:
        print(f"\n>>> Running {label} ({script_name})...")
        result = subprocess.run([sys.executable, str(script_dir / script_name)], check=False)
        if result.returncode != 0:
            print(f"\nERROR: Stage '{label}' failed with exit code {result.returncode}. Stopping pipeline.")
            return result.returncode

    with AUDIT_REPORT_PATH.open("r", encoding="utf-8") as f:
        audit = json.load(f)
    with PREPARE_METADATA_PATH.open("r", encoding="utf-8") as f:
        prep = json.load(f)
    with VERIFICATION_REPORT_PATH.open("r", encoding="utf-8") as f:
        verif = json.load(f)

    print("\n================ PIPELINE SUMMARY ================")
    print(f"Dataset:             {prep['dataset_repository']} ({prep['configuration']}, split={prep['split']})")
    print(f"Tokenizer:           {prep['tokenizer_id']} (rev={prep['tokenizer_revision']})")
    print(f"Original records:    {audit['total_records']} (non-empty={audit['non_empty_records']}, empty={audit['empty_records']})")
    print(f"Total characters:    {audit['reconstructed_text_characters']}")
    print(f"Total tokens:        {prep['total_token_count']}")
    print(f"Windows:             {prep['num_windows']} (max_length={prep['max_length']}, stride={prep['stride']})")
    print(f"Scored tokens:       {prep['total_scored_tokens']} (expected={prep['expected_scored_tokens']})")
    print(f"Verification passed: {verif['passed']}")
    print("==================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
