"""Blind manifest of the confirmatory IPIP-5 block (plan v3, section 6, task 0').

The manifest holds counts and hashes only. No answer, mean, distribution or other aggregate of
IPIP-5 responses is printed, written or sent anywhere. Answers stay in process memory.

Hash conventions (fixed here, before any IPIP-5 analysis):
- index list: SHA-256 of the ASCII string ",".join(str(i) for i in indices), where i is the
  0-based data-row index in data-final.csv (header excluded), in permutation order;
- 50-vector: SHA-256 of the 50 answers as unsigned bytes (np.uint8, item order of load_ipip).
Duplicate check: an IPIP-5 test person counts as a match if their vector hash equals the hash of
any of the 3600 people (train + test) of a block IPIP-1..4 (load_ipip offsets 0, 3600, 7200,
10800, as in adapter_identity_r2.py). Identical vectors from distinct archive rows are possible
(identical response patterns), so a nonzero count is reported, not resolved, here.
Pool check: an independent pass recomputes the first-lottery pool (random.Random(28477) < 0.025,
the rows IPIP-1..4 are drawn from) and counts IPIP-5 indices inside it; 0 by construction.
"""

import argparse
import csv
import datetime
import hashlib
import io
import json
import random
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from adapter_identity_ipip import PREFIX, load_ipip, load_ipip5


HERE = Path(__file__).resolve().parent
OFFSETS = {"ipip1": 0, "ipip2": 3600, "ipip3": 7200, "ipip4": 10800}


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index_digest(indices):
    return hashlib.sha256(",".join(str(int(i)) for i in indices).encode("ascii")).hexdigest()


def vector_digests(matrix):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != 50 or matrix.min() < 1 or matrix.max() > 5:
        raise ValueError("unexpected answer matrix shape or range")
    return [hashlib.sha256(row.astype(np.uint8).tobytes()).hexdigest() for row in matrix]


def first_lottery_pool(path):
    lottery = random.Random(28477)
    pool = set()
    with ZipFile(path) as archive, archive.open(PREFIX + "data-final.csv") as zipped:
        reader = csv.reader(io.TextIOWrapper(zipped, encoding="utf-8-sig", newline=""), delimiter="\t")
        next(reader)
        for index, _ in enumerate(reader):
            if lottery.random() < 0.025:
                pool.add(index)
    return pool


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=(Path(__file__).resolve().parents[4] / "work" / "adapter-evidence/ipip50.zip"))
    parser.add_argument("--output", type=Path, default=HERE / "ipip5-manifest.json")
    args = parser.parse_args()

    test, _, _, indices, drawn, eligible = load_ipip5(args.archive)
    test_hashes = vector_digests(test)
    del test
    matches, any_match = {}, set()
    for name, offset in OFFSETS.items():
        train, held, *_ = load_ipip(args.archive, offset=offset)
        block = set(vector_digests(np.concatenate([train, held])))
        del train, held
        hits = {k for k, h in enumerate(test_hashes) if h in block}
        matches[name] = len(hits)
        any_match |= hits
    pool = first_lottery_pool(args.archive)

    manifest = {
        "block": "IPIP-5",
        "plan": "input/ideas/text-vs-cohort-plan-v3.md#6",
        "answers_seen": False,
        "date": datetime.date.today().isoformat(),
        "git_head": git("rev-parse", "HEAD"),
        "git_worktree_dirty": bool(git("status", "--porcelain", "--", ".")),
        "loader_sha256": sha256_file(HERE / "adapter_identity_ipip.py"),
        "manifest_script_sha256": sha256_file(Path(__file__).resolve()),
        "archive_sha256": sha256_file(args.archive),
        "rows_passed_second_lottery": drawn,
        "eligible_rows": eligible,
        "test_rows": 1600,
        "index_list_sha256_test1600": index_digest(indices[:1600]),
        "index_list_sha256_all": index_digest(indices),
        "hash_convention": {
            "index_list": "sha256(','.join(str(i))) over 0-based data-row indices, permutation order",
            "vector": "sha256(np.uint8 50-vector bytes), load_ipip item order",
        },
        "vector_sha256_matches_test1600": {**matches, "any_block_unique_people": len(any_match)},
        "first_lottery_pool_size": len(pool),
        "index_overlap_with_first_lottery_pool": int(sum(int(i) in pool for i in indices)),
    }
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as output:
        output.write(text)
    print(text, end="")
