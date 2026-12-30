# WikiText-2 Research-Readiness Audit Report

**Audit Date (UTC):** `2026-12-26T15:03:00+00:00`  
**Final Recommendation:** **READY**  

All critical data-integrity, tokenizer-identity, mathematical windowing, target-coverage, and reproducibility checks passed without modifying the existing prepared dataset.

---

## Summary of Checks

| Task | Check | Status | Key Evidence |
| --- | --- | --- | --- |
| 1 | Preprocessing scripts audit | **PASS** | Exact text preservation, `add_special_tokens=False`, dynamic `score_start`, `newline="\n"` |
| 2 | Original dataset & SHA-256 | **PASS** | 4,358/4,358 records match HF `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`); SHA-256 matches |
| 3 | Tokenizer identity & stream | **PASS** | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`), 298,939 tokens, 0 special tokens |
| 4 | Mathematical windowing | **PASS** | 145 windows, 298,938 scored targets (`1..298938`), 0 gaps, 0 duplicates |
| 5 | Reproducibility | **PASS** | Byte-identical `test_text.txt` and `test_windows.jsonl` in isolated temp run |
| 6 | Experiment suitability | **PASS** | Suitable for A/B/C/D & controls on `Qwen2.5-7B-Instruct`; separate from BIRD training |
| 7 | Statistical considerations | **PASS (with note)** | Paired window design valid now; article-level bootstrap needs boundary mapping |

---

## Detailed Findings

### Task 1 — Preprocessing Scripts Audit
Inspected `common.py`, `download_wikitext.py`, `audit_wikitext.py`, `prepare_wikitext.py`, `verify_wikitext.py`, and `run_all.py`:
- `download_wikitext.py` loads `Salesforce/wikitext` (`wikitext-2-raw-v1`) and writes `test_original.jsonl` without stripping, filtering, or normalizing text.
- `common.py` reconstructs text via `"\n".join(record["text"] for record in records)` and enforces UTF-8 with `newline="\n"`, preventing Windows CRLF line-ending drift.
- `prepare_wikitext.py` resolves and pins the Hugging Face commit SHA, sets `add_special_tokens=False`, and computes `score_start = prev_end - start` dynamically from the previous window's actual end.
- `verify_wikitext.py` independently checks file existence, text equality, window bounds, consecutive IDs, token types, non-negativity, and exact coverage `1 .. total_token_count - 1`.

### Task 2 — Original Dataset Verification
- Independently loaded `Salesforce/wikitext` (`wikitext-2-raw-v1`, `split="test"`) from Hugging Face and compared all `4,358` records in order against `datasets/wikitext/test_original.jsonl`: **100% exact match**.
- Confirmed `2,891` non-empty records and `1,467` blank records retained.
- Independently reconstructed the text and compared byte-for-byte with `datasets/wikitext/qwen2.5-7b/test_text.txt` (`1,289,979` characters): **exact match**.
- Independently computed SHA-256: `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc` (**matches reported checksum**).

### Task 3 — Tokenizer Identity Verification
- Loaded `Qwen/Qwen2.5-7B-Instruct` at exact revision `a09a35458c702b33eeacc393d103063234e8bc28` (`Qwen2Tokenizer`, `vocab_size = 151,643`).
- Independently re-tokenized `test_text.txt` with `add_special_tokens=False`: **`298,939` tokens** (exact match).
- Checked all `14` special token IDs (`151643..151656`, including `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`): **`0` occurrences** in the token stream. No chat template or unintended BOS/EOS tokens were added.

### Task 4 — Mathematical Window Verification
Independently reconstructed and verified all `145` windows (`window_id` `0` through `144`):
- **Window 0:** `start_token=0`, `end_token=4096`, length `4096`, `score_start=1`, `scored_tokens=4095`.
- **Windows 1..143:** `start_token` advances by `stride=2048`, `overlap=2048`, `score_start=2048`, `scored_tokens=2048`.
- **Window 144 (final):** `start_token=294912`, `end_token=298939`, length `4027`, `overlap=2048`, `score_start=2048`, `scored_tokens=1979`.
- **Global target coverage:** Collected every scored global position `start_token + local_pos` across all 145 windows: **`298,938` positions**, **`0` duplicates**, **`0` gaps**, exact match to `[1, 2, ..., 298938]`.

### Task 5 — Reproducibility Test
Re-ran text reconstruction, tokenization, and window generation in an isolated temporary directory without touching the existing dataset:
- Token count: `298,939` (exact match)
- Window count: `145` (exact match)
- All `145` windows (`input_ids`, `start_token`, `end_token`, `score_start`, `scored_tokens`): **100% identical**
- `test_text.txt` SHA-256: `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc` (exact match)
- `test_windows.jsonl` SHA-256: `498bdc909fe0609641873bd1264564b84ec368e63c7617edcb89b7ef8a5bd75a` (exact match)
- Only timestamp fields (`prepared_date_utc`) differ.

### Task 6 — Suitability for the Intended Experiment
- **`wikitext-2-raw-v1`:** Suitable for next-token prediction; raw text preserves natural casing and punctuation without `<unk>` token artifacts.
- **Scale (`298,939` tokens):** Appropriate for controlled perplexity, cross-entropy, KL divergence, and top-1 agreement comparisons.
- **Context & Stride (`4096` / `2048`):** Correctly implemented with 2,048-token context overlap and zero double-counting.
- **Sharing across A/B/C/D:** Valid and recommended for `Qwen2.5-7B-Instruct` (A, B, C, D, and no-adapter controls) so all runs score identical token positions.
- **Separation from BIRD training:** Must remain strictly separate; never use WikiText-2 `test` for LoRA training or tuning.
- **Cross-model reuse:** Token IDs in `test_windows.jsonl` are **not** interchangeable across different model tokenizers. Other model families must re-tokenize from `test_original.jsonl`.

### Task 7 — Statistical Considerations
- **Token non-independence:** Individual tokens are autocorrelated within sentences, articles, and KV-cache windows; treating `298,938` tokens as independent observations would underestimate variance.
- **Record structure:** The `4,358` records in `test_original.jsonl` are individual lines (paragraphs, section headings, and blank lines), **not** independent documents.
- **Recommended analysis:** Use **paired comparisons** across the exact same windows/positions (e.g., A vs B for BF16 vs FP8 KV cache; C vs D for NF4+BF16 vs NF4+FP8 KV cache), and use **clustered/block bootstrap** for confidence intervals.
- **Article-level bootstrap:** Not directly possible from `test_windows.jsonl` alone because document/article boundaries are not stored in the windowed JSONL. If article-level bootstrap is desired later, create an auxiliary token-to-article mapping from `test_original.jsonl` without altering `test_windows.jsonl`.

---

## Problems & Corrections Required
- **Problems found:** None.
- **Corrections required before evaluation:** None.
