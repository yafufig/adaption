"""Verify repeat coverage in Twin-2K-500 without reporting validation or test outcomes."""

import argparse
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path


EXPECTED_REPEAT_CHECKSUM = "09ec1a88bdd48fec95963da3102df0ca467378bf729cbc1c0b869b0f1e4fb942"


def read_participant_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    people = {row["pid"]: row for row in rows}
    if len(people) != len(rows):
        raise ValueError(f"{path} contains duplicate participant identifiers")
    return people, reader.fieldnames


def normalized(key):
    return (key or "").strip().casefold()


def coverage(before, after, ids, columns, training_pricing_agreement):
    by_person = [sum(bool(normalized(before[p][c]) and normalized(after[p][c]))
                     for c in columns) for p in ids]
    paired = sum(by_person)
    report = {
        "people": len(ids),
        "raw_columns": len(columns),
        "paired_observations": paired,
        "paired_columns": sum(any(normalized(before[p][c]) and normalized(after[p][c])
                                  for p in ids) for c in columns),
        "median_paired_columns": statistics.median(by_person),
        "min_paired_columns": min(by_person),
        "max_paired_columns": max(by_person),
    }
    if training_pricing_agreement:
        equal = sum(normalized(before[p][c]) == normalized(after[p][c])
                    for p in ids for c in columns
                    if normalized(before[p][c]) and normalized(after[p][c]))
        report["raw_exact_agreement_pooled_train_only"] = equal / paired
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_csv", type=Path)
    parser.add_argument("repeat_csv", type=Path)
    parser.add_argument("prepared_jsonl_gz", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before, initial_columns = read_participant_csv(args.original_csv)
    after, repeat_columns = read_participant_csv(args.repeat_csv)
    repeat_digest = hashlib.sha256(args.repeat_csv.read_bytes()).hexdigest()
    if repeat_digest != EXPECTED_REPEAT_CHECKSUM:
        raise ValueError(f"Unexpected repeat wave checksum: {repeat_digest}")
    if set(before) != set(after):
        raise ValueError("Participant ID sets differ between the source and repeat wave")
    common = [column for column in repeat_columns if column != "pid" and column in initial_columns]
    with gzip.open(args.prepared_jsonl_gz, "rt", encoding="utf-8") as file:
        split_by_key = {row["participant_group"]: row["split"] for row in map(json.loads, file)}
    by_split = {}
    for pid in before:
        pseudonym = hashlib.sha256(("Twin-2K-500:" + pid).encode()).hexdigest()[:20]
        by_split.setdefault(split_by_key[pseudonym], []).append(pid)
    pricing = [column for column in common if column.startswith("QID9_")]
    other = [column for column in common if not column.startswith("QID9_")]
    report = {
        "wave1_sha256": hashlib.sha256(args.original_csv.read_bytes()).hexdigest(),
        "wave4_sha256": repeat_digest,
        "matched_people": len(before),
        "overlapping_source_columns_excluding_pid": len(common),
        "bfi_item_columns_in_repeat": sum(column.startswith("QID25_") for column in common),
        "summary": {
            split: {
                "pricing": coverage(before, after, by_split[split], pricing, split == "train"),
                "other": coverage(before, after, by_split[split], other, False),
            }
            for split in ("train", "validation", "test")
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
