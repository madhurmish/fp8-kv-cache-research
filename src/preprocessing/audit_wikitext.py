"""Audit the saved original WikiText-2 test records without modifying content."""

from __future__ import annotations

from datetime import datetime, timezone

from common import (
    AUDIT_REPORT_PATH,
    ORIGINAL_JSONL_PATH,
    RESULTS_DIR,
    load_jsonl,
    reconstruct_text,
    sha256_text,
    write_json,
)


def _preview(text: str, max_chars: int = 120) -> str:
    if len(text) <= max_chars:
        return repr(text)
    return repr(text[:max_chars] + "...")


def main() -> int:
    if not ORIGINAL_JSONL_PATH.exists():
        raise FileNotFoundError(f"Original dataset file not found: {ORIGINAL_JSONL_PATH}")

    records = load_jsonl(ORIGINAL_JSONL_PATH)
    total_records = len(records)

    missing_text_indices: list[int] = []
    non_string_indices: list[int] = []
    empty_records = 0
    non_empty_records = 0
    whitespace_only_non_empty = 0
    total_record_chars = 0

    for idx, rec in enumerate(records):
        if "text" not in rec:
            missing_text_indices.append(idx)
            continue
        val = rec["text"]
        if not isinstance(val, str):
            non_string_indices.append(idx)
            continue
        total_record_chars += len(val)
        if len(val) == 0:
            empty_records += 1
        else:
            non_empty_records += 1
            if val.strip() == "":
                whitespace_only_non_empty += 1

    if missing_text_indices:
        raise ValueError(f"Records missing 'text' field at indices: {missing_text_indices[:10]}")
    if non_string_indices:
        raise ValueError(f"Records with non-string 'text' at indices: {non_string_indices[:10]}")

    reconstructed = reconstruct_text(records)
    reconstructed_chars = len(reconstructed)
    checksum = sha256_text(reconstructed)

    mid = total_records // 2
    examples = {
        "beginning": [
            {"index": i, "length": len(records[i]["text"]), "preview": _preview(records[i]["text"])}
            for i in range(min(5, total_records))
        ],
        "middle": [
            {"index": i, "length": len(records[i]["text"]), "preview": _preview(records[i]["text"])}
            for i in range(max(0, mid - 2), min(total_records, mid + 3))
        ],
        "end": [
            {"index": i, "length": len(records[i]["text"]), "preview": _preview(records[i]["text"])}
            for i in range(max(0, total_records - 5), total_records)
        ],
    }

    report = {
        "audit_date_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(ORIGINAL_JSONL_PATH.name),
        "total_records": total_records,
        "non_empty_records": non_empty_records,
        "empty_records": empty_records,
        "whitespace_only_non_empty_records": whitespace_only_non_empty,
        "total_record_characters": total_record_chars,
        "reconstructed_text_characters": reconstructed_chars,
        "all_records_have_text_field": True,
        "all_text_values_are_strings": True,
        "reconstructed_text_sha256": checksum,
        "examples": examples,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(AUDIT_REPORT_PATH, report)

    print("=== WikiText-2 Original Test Split Audit ===")
    print(f"Total records:               {total_records}")
    print(f"Non-empty records:           {non_empty_records}")
    print(f"Empty records:               {empty_records}")
    print(f"Total record characters:     {total_record_chars}")
    print(f"Reconstructed characters:    {reconstructed_chars}")
    print(f"Reconstructed SHA-256:       {checksum}")
    print("Sample records (beginning / middle / end):")
    for section, items in examples.items():
        print(f"  [{section}]")
        for item in items:
            print(f"    idx={item['index']} (len={item['length']}): {item['preview']}")
    print(f"Saved audit report to {AUDIT_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
