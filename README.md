# FP8 KV-Cache Quantization in LoRA-Adapted LLMs

## Project Purpose

This research project investigates whether using **FP8** instead of **BF16** for an LLM's key-value (KV) cache causes a measurable change in language-modelling quality, and how it affects memory usage and inference performance across four experimental configurations (plus no-adapter controls):

- **A:** BF16 base-model weights + frozen LoRA adapter + BF16 KV cache
- **B:** BF16 base-model weights + frozen LoRA adapter + FP8 KV cache
- **C:** 4-bit NF4 base-model weights + frozen LoRA adapter + BF16 KV cache
- **D:** 4-bit NF4 base-model weights + frozen LoRA adapter + FP8 KV cache

The current stage covers **only** downloading, auditing, tokenizing, and validating the **WikiText-2** evaluation dataset for next-token prediction metrics (perplexity, cross-entropy, KL divergence between BF16 and FP8 next-token distributions, and top-1 prediction agreement). No LoRA training or model inference has been run.

> **Important:** The WikiText-2 `test` split is strictly an evaluation dataset. Do not use it to train or tune any LoRA adapter.

---

## Dataset & Tokenizer Configuration

| Setting | Value |
| --- | --- |
| Dataset repository | `Salesforce/wikitext` |
| Configuration | `wikitext-2-raw-v1` |
| Split | `test` |
| Tokenizer | `Qwen/Qwen2.5-7B-Instruct` |
| `add_special_tokens` | `False` |
| Maximum window length | `4096` tokens |
| Stride | `2048` tokens |

---

## Folder Structure

```text
fp8-kv-cache-research/
├── datasets/
│   └── wikitext/
│       ├── test_original.jsonl
│       ├── download_metadata.json
│       └── qwen2.5-7b/
│           ├── test_text.txt
│           ├── test_windows.jsonl
│           └── metadata.json
├── docs/
│   └── WIKITEXT_PREPARATION.md
├── logs/
│   └── wikitext_pipeline.log
├── results/
│   └── wikitext/
│       ├── audit_report.json
│       └── verification_report.json
├── src/
│   └── preprocessing/
│       ├── common.py
│       ├── download_wikitext.py
│       ├── audit_wikitext.py
│       ├── prepare_wikitext.py
│       ├── verify_wikitext.py
│       └── run_all.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Installation Instructions (Windows PowerShell)

1. Ensure **Python 3.12** is installed.
2. Open PowerShell in `fp8-kv-cache-research/`:
   ```powershell
   python -m venv .venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(If you want PowerShell to allow `.venv\Scripts\Activate.ps1` permanently for your user account, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

Only dataset-preparation libraries (`datasets`, `transformers`, `huggingface_hub`, `pandas`, `numpy`) are installed at this stage. PyTorch, vLLM, bitsandbytes, and CUDA packages are intentionally excluded.

---

## Commands to Execute

Run the entire pipeline with a single command:

```powershell
.\.venv\Scripts\python.exe src\preprocessing\run_all.py
```

Or run each stage individually:

```powershell
.\.venv\Scripts\python.exe src\preprocessing\download_wikitext.py
.\.venv\Scripts\python.exe src\preprocessing\audit_wikitext.py
.\.venv\Scripts\python.exe src\preprocessing\prepare_wikitext.py
.\.venv\Scripts\python.exe src\preprocessing\verify_wikitext.py
```

---

## Output Files

- `datasets/wikitext/test_original.jsonl`: Unmodified `test` split records (`4,358` records).
- `datasets/wikitext/download_metadata.json`: Dataset repository, split counts, features, download date, and library versions.
- `results/wikitext/audit_report.json`: Record counts, character counts, sample previews, type checks, and SHA-256 checksum.
- `datasets/wikitext/qwen2.5-7b/test_text.txt`: Reconstructed continuous evaluation text (`1,289,979` characters).
- `datasets/wikitext/qwen2.5-7b/test_windows.jsonl`: `145` overlapping token windows (`max_length=4096`, `stride=2048`), scoring `298,938` target tokens exactly once.
- `datasets/wikitext/qwen2.5-7b/metadata.json`: Tokenizer revision, counts, and windowing configuration.
- `results/wikitext/verification_report.json`: Results of all 17 automated integrity and coverage checks.

---

## Verification Checks

`verify_wikitext.py` verifies:
- All input, output, and metadata files exist and are readable.
- `test_text.txt` matches the reconstructed original records byte-for-byte.
- Window count >= 1, all window lengths are in `[2, 4096]`, and window IDs are consecutive.
- Start/end indices match `input_ids` length and advance by `stride = 2048`.
- `score_start` equals `1` for window 0 and `prev_end - start_token` for subsequent windows.
- Every eligible target token (`1 .. total_token_count - 1`) is scored **exactly once** (`298,938` scored tokens out of `298,939` total tokens).
- All token IDs are non-negative integers and stored metadata matches actual files.

---

## Current Limitations

- **Dataset preparation only:** No model weights have been downloaded, no LoRA adapter has been trained, and no BF16/FP8 KV-cache inference has been executed.
- **Platform note:** Preparing this dataset on Windows does **not** mean later inference engines (such as vLLM with FP8 KV-cache support) will run natively on Windows; GPU evaluation will likely require Linux or WSL2 with compatible CUDA drivers.

---

## Next Steps for Model Evaluation

1. Set up the GPU evaluation environment (Linux/WSL2 with CUDA, PyTorch, and the chosen inference/KV-cache backend).
2. Implement cache-aware evaluation that genuinely populates and reuses the **BF16** or **FP8** KV cache over `datasets/wikitext/qwen2.5-7b/test_windows.jsonl`, scoring only `input_ids[score_start:]` per window.
3. Run configurations **A, B, C, D** and no-adapter controls, recording perplexity, cross-entropy, KL divergence (BF16 vs FP8), and top-1 prediction agreement.
