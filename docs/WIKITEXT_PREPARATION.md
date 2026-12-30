# WikiText-2 Dataset Preparation Record

## 1. Overview

This document records the exact procedure, preprocessing decisions, observed counts, and software versions used to prepare the **WikiText-2** (`wikitext-2-raw-v1`, `test` split) evaluation dataset for `Qwen/Qwen2.5-7B-Instruct`.

## 2. Source Dataset & Download

- **Repository:** `Salesforce/wikitext`
- **Configuration:** `wikitext-2-raw-v1`
- **Download Date (UTC):** `2026-12-26T14:54:45.705227+00:00`
- **Available Splits Observed:**
  - `train`: `36,718` records
  - `validation`: `3,760` records
  - `test`: `4,358` records
- **Feature Schema:** `{"text": Value("string")}`
- **Preservation Policy:** All `4,358` `test` records were written to `datasets/wikitext/test_original.jsonl` in original order without stripping whitespace, deleting empty lines, or normalizing headings.

## 3. Original Dataset Audit

Performed by `src/preprocessing/audit_wikitext.py` (`results/wikitext/audit_report.json`):

- **Total records:** `4,358`
- **Non-empty records:** `2,891`
- **Empty records (`len(text) == 0`):** `1,467`
- **Whitespace-only non-empty records:** `0`
- **Sum of individual record character lengths:** `1,285,622`
- **Reconstructed text character length:** `1,289,979`
- **Reconstructed text SHA-256:** `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc`
- **Type & schema checks:** All `4,358` records contain a `"text"` field of type `str`.

### Text Reconstruction Decision
Records were joined in original order using `"\n".join(record["text"] for record in records)` and written to `datasets/wikitext/qwen2.5-7b/test_text.txt` with explicit Unix line endings (`newline="\n"`). This preserves line boundaries between all `4,358` records (`1,285,622 + 4,357 = 1,289,979` characters) and ensures identical byte-level input across Windows and Linux evaluation environments.

## 4. Tokenization & Sliding-Window Preparation

Performed by `src/preprocessing/prepare_wikitext.py` (`datasets/wikitext/qwen2.5-7b/metadata.json`):

- **Tokenizer:** `Qwen/Qwen2.5-7B-Instruct` (`Qwen2Tokenizer`, `vocab_size = 151,643`)
- **Tokenizer Revision (HF commit SHA):** `a09a35458c702b33eeacc393d103063234e8bc28`
- **Special Tokens:** `add_special_tokens=False` (continuous evaluation stream)
- **Total Token Count:** `298,939`
- **Window Parameters:** `max_length = 4096`, `stride = 2048`
- **Total Windows Generated:** `145`
- **Total Scored Target Tokens:** `298,938` (`total_token_count - 1`)

### Non-Overlapping Target Scoring Logic
- **Window 0:** `start_token = 0`, `end_token = 4096`, `score_start = 1`, `scored_tokens = 4095`. Token at local index `0` has no preceding context and is not scored.
- **Subsequent Windows (`i >= 1`):** `start_token` advances by `stride = 2048`. Rather than hardcoding `score_start = 2048`, `score_start` is computed dynamically from the previous window's actual end (`prev_end - start_token`), ensuring every token from global index `1` through `298,938` is scored **exactly once** while retaining up to `2,048` preceding tokens as context.

## 5. Verification Results

Performed by `src/preprocessing/verify_wikitext.py` (`results/wikitext/verification_report.json`):

- All **17 / 17** automated checks passed (`passed: true`), confirming file existence, text fidelity, window bounds, consecutive window IDs, non-negative integer token IDs, exact target coverage (`298,938 == 298,939 - 1`), and metadata consistency.

## 6. Software Environment & Package Versions

- **OS:** Windows (`Microsoft Windows NT 10.0.22621.0`)
- **Python:** `3.12.10` (inside `.venv`)
- **Key Libraries:**
  - `datasets==5.2.0`
  - `transformers==5.27.1`
  - `huggingface_hub==2.8.0`
  - `pandas==3.1.2`
  - `numpy==2.5.5`
  - `pyarrow==27.0.0`
  - `tokenizers==0.23.3`

Full pinned environment is recorded in `requirements.txt`.
