"""Verify the prepared WikiText-2 tokenized windows and metadata."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from common import (
    MAX_LENGTH,
    ORIGINAL_JSONL_PATH,
    PREPARE_METADATA_PATH,
    RESULTS_DIR,
    STRIDE,
    TEST_TEXT_PATH,
    TEST_WINDOWS_PATH,
    VERIFICATION_REPORT_PATH,
    load_jsonl,
    reconstruct_text,
    sha256_text,
    write_json,
)


def main() -> int:
    checks: dict[str, bool] = {}
    errors: list[str] = []

    def record_check(name: str, passed: bool, error_msg: str = "") -> None:
        checks[name] = passed
        if not passed and error_msg:
            errors.append(error_msg)

    # 1. File existence & readability
    orig_ok = ORIGINAL_JSONL_PATH.is_file()
    record_check("original_test_file_exists", orig_ok, f"Missing {ORIGINAL_JSONL_PATH}")

    text_ok = TEST_TEXT_PATH.is_file()
    record_check("prepared_text_file_exists", text_ok, f"Missing {TEST_TEXT_PATH}")

    win_ok = TEST_WINDOWS_PATH.is_file()
    record_check("prepared_windows_file_exists", win_ok, f"Missing {TEST_WINDOWS_PATH}")

    meta_ok = PREPARE_METADATA_PATH.is_file()
    record_check("metadata_file_exists", meta_ok, f"Missing {PREPARE_METADATA_PATH}")

    if not (orig_ok and text_ok and win_ok and meta_ok):
        write_json(
            VERIFICATION_REPORT_PATH,
            {
                "verified_date_utc": datetime.now(timezone.utc).isoformat(),
                "passed": False,
                "checks": checks,
                "errors": errors,
            },
        )
        raise FileNotFoundError("; ".join(errors))

    orig_records = load_jsonl(ORIGINAL_JSONL_PATH)
    reconstructed_from_orig = reconstruct_text(orig_records)
    text_from_file = TEST_TEXT_PATH.read_text(encoding="utf-8")
    with PREPARE_METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    windows = load_jsonl(TEST_WINDOWS_PATH)

    # 2. Text consistency with original
    text_matches = (text_from_file == reconstructed_from_orig)
    record_check("prepared_text_matches_original", text_matches, "test_text.txt differs from reconstructed original.")

    # 3. Window count >= 1
    has_windows = len(windows) >= 1
    record_check("at_least_one_window", has_windows, "No windows found in test_windows.jsonl.")

    # 4. Per-window invariants
    max_len_ok = True
    min_len_ok = True
    consecutive_ids_ok = True
    bounds_ok = True
    overlap_ok = True
    score_start_ok = True
    scored_tokens_ok = True
    token_types_ok = True
    token_non_neg_ok = True

    total_tokens = metadata.get("total_token_count", -1)
    prev_start = None
    prev_end = None
    covered_global_targets: list[int] = []

    for expected_id, w in enumerate(windows):
        wid = w.get("window_id")
        start = w.get("start_token")
        end = w.get("end_token")
        ids = w.get("input_ids", [])
        score_start = w.get("score_start")
        scored_tokens = w.get("scored_tokens")

        if wid != expected_id:
            consecutive_ids_ok = False
        if len(ids) > MAX_LENGTH:
            max_len_ok = False
        if len(ids) <= 1:
            min_len_ok = False
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= total_tokens and (end - start) == len(ids)):
            bounds_ok = False

        if expected_id == 0:
            if start != 0 or score_start != 1:
                score_start_ok = False
        else:
            if start != prev_start + STRIDE:
                overlap_ok = False
            if score_start != prev_end - start:
                score_start_ok = False

        if scored_tokens != len(ids) - score_start:
            scored_tokens_ok = False

        for tid in ids:
            if not isinstance(tid, int) or isinstance(tid, bool):
                token_types_ok = False
                break
            if tid < 0:
                token_non_neg_ok = False
                break

        for local_pos in range(score_start, len(ids)):
            covered_global_targets.append(start + local_pos)

        prev_start = start
        prev_end = end

    record_check("no_window_exceeds_max_length", max_len_ok, f"A window exceeded {MAX_LENGTH} tokens.")
    record_check("no_window_empty_or_single_token", min_len_ok, "A window had <= 1 token.")
    record_check("window_ids_consecutive", consecutive_ids_ok, "Window IDs are not consecutive starting at 0.")
    record_check("window_start_end_valid", bounds_ok, "Window start/end bounds do not match input_ids length.")
    record_check("windows_expected_overlap", overlap_ok, f"Window starts do not advance by stride={STRIDE}.")
    record_check("score_start_correct", score_start_ok, "score_start does not match previous window end.")
    record_check("scored_tokens_matches_window", scored_tokens_ok, "scored_tokens != len(input_ids) - score_start.")
    record_check("all_token_ids_integers", token_types_ok, "Non-integer token ID found.")
    record_check("all_token_ids_non_negative", token_non_neg_ok, "Negative token ID found.")

    # 5. Exact global target coverage: 1 .. total_tokens - 1
    total_scored = sum(w["scored_tokens"] for w in windows)
    expected_scored = total_tokens - 1
    total_scored_ok = (total_scored == expected_scored) and (covered_global_targets == list(range(1, total_tokens)))
    record_check(
        "total_scored_equals_total_tokens_minus_1",
        total_scored_ok,
        f"Total scored={total_scored}, expected={expected_scored}, exact_range_match={covered_global_targets == list(range(1, total_tokens))}.",
    )

    # 6. Metadata matches actual files
    meta_match = (
        metadata.get("record_count") == len(orig_records)
        and metadata.get("reconstructed_text_characters") == len(text_from_file)
        and metadata.get("reconstructed_text_sha256") == sha256_text(text_from_file)
        and metadata.get("num_windows") == len(windows)
        and metadata.get("total_scored_tokens") == total_scored
        and metadata.get("max_length") == MAX_LENGTH
        and metadata.get("stride") == STRIDE
    )
    record_check("metadata_matches_actual_files", meta_match, "Stored metadata does not match actual files.")

    all_passed = all(checks.values())
    report = {
        "verified_date_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all_passed,
        "summary": {
            "record_count": len(orig_records),
            "total_token_count": total_tokens,
            "num_windows": len(windows),
            "total_scored_tokens": total_scored,
            "expected_scored_tokens": expected_scored,
        },
        "checks": checks,
        "errors": errors,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(VERIFICATION_REPORT_PATH, report)

    print("=== WikiText-2 Verification Summary ===")
    for name, ok in checks.items():
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}")
    print(f"Overall verification passed: {all_passed}")
    print(f"Saved verification report to {VERIFICATION_REPORT_PATH}")

    if not all_passed:
        raise RuntimeError("Verification failed: " + "; ".join(errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
