"""Role-separated access to the confirmatory IPIP-5 block (plan v3 section 6, task 0').

Standard library and NumPy only: no torch, no adapter_identity_* imports, nothing runs on import.
The selection rule is the one of adapter_identity_ipip.load_ipip5 (frozen; its code is unchanged),
factored out here so that history inputs and CSN targets can be loaded separately.

- select_ipip5_rows(path): archive row indices only (permutation order) plus the two counts.
- load_ipip5_inputs(path): the 40 history columns (EXT, AGR, EST, OPN) of the 1 600 test people.
- load_ipip5_targets(path): the 10 CSN columns of the 1 600 test people; refuses to run until
  ipip5-predictions-manifest.json is tracked by git and unchanged relative to HEAD.
- load_reserve_inputs / load_reserve_targets (plan v3.21): the same for reserve rows indices[1600:2400];
  targets refuse until ipip5-reserve-predictions-manifest.json is committed. `python ipip5_access.py
  --reserve-manifest` writes ipip5-reserve-manifest.json (index hashes and counts only).

Both loaders re-check the archive SHA-256 and the two index-list hashes against the frozen
ipip5-manifest.json and raise on any mismatch.

Form of load_ipip5_inputs (chosen for drop-in use by code written for load_ipip's test matrix):
inputs is a float64 array of shape (1600, 50) in load_ipip column order EXT1..10, AGR1..10,
CSN1..10, EST1..10, OPN1..10. Columns 0..19 and 30..49 hold the answers 1..5 as floats; columns
20..29 (CSN, the target np.arange(20, 30)) are NaN. The histories returned with it index only
columns 0..19 and 30..49, so history code runs unchanged; any read of a target column yields NaN,
which propagates and makes json.dumps(..., allow_nan=False) fail instead of leaking silently.
Code that needs integer answers must cast the history columns explicitly
(inputs[:, cols].astype(np.int64)); casting the whole matrix raises on NaN.

Answers must stay local; do not print or aggregate them.
"""

import csv
import hashlib
import io
import json
import random
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
FROZEN_MANIFEST = HERE / "ipip5-manifest.json"
PREDICTIONS_MANIFEST = HERE / "ipip5-predictions-manifest.json"

# Copies of adapter_identity_ipip.POSITIVE / PREFIX (equality is checked by ipip5_manifest_addendum.py).
POSITIVE = {"EXT": (1, 3, 5, 7, 9), "AGR": (2, 4, 6, 8, 9, 10), "CSN": (1, 3, 5, 7, 9, 10),
            "EST": (2, 4), "OPN": (1, 3, 5, 7, 8, 9, 10)}
PREFIX = "IPIP-FFM-data-8Nov2018/"
MEMBER = PREFIX + "data-final.csv"
COLUMNS = [f"{name}{i}" for name in POSITIVE for i in range(1, 11)]   # load_ipip order
TARGET = np.arange(20, 30)                                             # CSN1..CSN10
HISTORY = np.concatenate([np.arange(0, 20), np.arange(30, 50)])        # EXT, AGR, EST, OPN
TEST_ROWS = 1600


def csv_reader(stream):
    """The exact parser used by load_ipip / load_ipip5."""
    return csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""), delimiter="\t")


def index_digest(indices):
    """SHA-256 of ASCII ','.join(decimal 0-based data-row indices); no spaces, no trailing newline."""
    return hashlib.sha256(",".join(str(int(i)) for i in indices).encode("ascii")).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_ipip5_rows(path):
    """Selection rule of load_ipip5, returning (indices, drawn, eligible) only.

    indices: np.int64 archive data-row indices (0-based, header excluded) of all eligible rows in
    np.random.default_rng(50506) permutation order; indices[:1600] are the test people.
    The 50 answers of a drawn row are read only to apply the validity filter and are discarded.
    """
    first, second = random.Random(28477), random.Random(50505)
    drawn, source_index = 0, []
    with ZipFile(path) as archive, archive.open(MEMBER) as zipped:
        reader = csv_reader(zipped)
        header = next(reader)
        pos = [header.index(name) for name in COLUMNS]
        ipc = header.index("IPC")
        for index, row in enumerate(reader):
            if first.random() < 0.025:
                continue
            if second.random() >= 0.01:
                continue
            drawn += 1
            if len(row) <= ipc or row[ipc] != "1":
                continue
            if all(row[i] in ("1", "2", "3", "4", "5") for i in pos):
                source_index.append(index)
    if len(source_index) < TEST_ROWS:
        raise ValueError(f"Insufficient complete response rows: {len(source_index)}")
    order = np.random.default_rng(50506).permutation(len(source_index))
    return np.asarray(source_index, dtype=np.int64)[order], drawn, len(source_index)


def verify_selection(path, indices, drawn, eligible):
    """Raise unless archive, counts and index-list hashes equal the frozen ipip5-manifest.json."""
    frozen = json.loads(FROZEN_MANIFEST.read_text())
    checks = {
        "archive_sha256": sha256_file(path) == frozen["archive_sha256"],
        "rows_passed_second_lottery": drawn == frozen["rows_passed_second_lottery"],
        "eligible_rows": eligible == frozen["eligible_rows"],
        "index_list_sha256_test1600": index_digest(indices[:TEST_ROWS]) == frozen["index_list_sha256_test1600"],
        "index_list_sha256_all": index_digest(indices) == frozen["index_list_sha256_all"],
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"IPIP-5 selection does not match the frozen manifest: {failed}")
    return checks


def _read_answers(path, indices, columns):
    """Answers (int64, shape (len(indices), len(columns))) for the given data rows, rows in the
    order of `indices`, columns given as load_ipip column positions. Private: no role guard."""
    columns = [int(c) for c in columns]
    slot = {int(i): k for k, i in enumerate(indices)}
    if len(slot) != len(indices):
        raise ValueError("duplicate row indices")
    out = np.zeros((len(indices), len(columns)), dtype=np.int64)
    seen = 0
    with ZipFile(path) as archive, archive.open(MEMBER) as zipped:
        reader = csv_reader(zipped)
        header = next(reader)
        pos = [header.index(COLUMNS[c]) for c in columns]
        for index, row in enumerate(reader):
            k = slot.get(index)
            if k is None:
                continue
            values = [row[i] for i in pos]
            if not all(v in ("1", "2", "3", "4", "5") for v in values):
                raise ValueError("selected row failed the answer filter on re-read")
            out[k] = [int(v) for v in values]
            seen += 1
    if seen != len(slot):
        raise ValueError("not every selected row was found on re-read")
    return out


def _prompts_and_histories(path):
    with ZipFile(path) as archive:
        code = dict(line.split("\t", 1) for line in archive.read(PREFIX + "codebook.txt").decode().splitlines() if "\t" in line)
    prompts = [code[item] for item in COLUMNS]
    directions = {name: np.isin(np.arange(1, 11), keys) for name, keys in POSITIVE.items()}
    histories = []
    for blocks, start in ((["EXT", "AGR"], 0), (["EST", "OPN"], 30)):
        groups = [10 * i + np.flatnonzero(directions[name] == direction)
                  for i, name in enumerate(blocks) for direction in (False, True)]
        histories.append((np.arange(start, start + 20), groups))
    return prompts, histories


def load_ipip5_inputs(path):
    """History inputs of the 1 600 IPIP-5 test people (no CSN answers are read).

    Returns (inputs, prompts, histories, indices, drawn, eligible):
    inputs (1600, 50) float64 with NaN in CSN columns 20..29 (see module docstring); prompts are the
    50 codebook statements (load_ipip order); histories have the load_ipip format (E+A -> C,
    ES+O -> C); indices are all eligible rows in permutation order (indices[:1600] = test rows).
    """
    indices, drawn, eligible = select_ipip5_rows(path)
    verify_selection(path, indices, drawn, eligible)
    inputs = np.full((TEST_ROWS, len(COLUMNS)), np.nan, dtype=np.float64)
    inputs[:, HISTORY] = _read_answers(path, indices[:TEST_ROWS], HISTORY)
    prompts, histories = _prompts_and_histories(path)
    return inputs, prompts, histories, indices, drawn, eligible


def predictions_committed(manifest=PREDICTIONS_MANIFEST):
    """True only if the predictions manifest exists, is tracked by git, is present in HEAD and
    is identical to HEAD in both the index and the working tree."""
    manifest = Path(manifest).resolve()
    if not manifest.is_file():
        return False

    def git(*args):
        return subprocess.run(["git", *args], cwd=manifest.parent, capture_output=True, text=True)

    root = git("rev-parse", "--show-toplevel")
    if root.returncode != 0:
        return False
    top = Path(root.stdout.strip()).resolve()
    rel = manifest.relative_to(top).as_posix()

    def git(*args):  # noqa: F811 -- run from the repository root so the root-relative path resolves (fix 2026-12-06)
        return subprocess.run(["git", *args], cwd=top, capture_output=True, text=True)

    return (git("ls-files", "--error-unmatch", "--", rel).returncode == 0
            and git("cat-file", "-e", f"HEAD:{rel}").returncode == 0
            and git("diff", "--quiet", "HEAD", "--", rel).returncode == 0
            and git("diff", "--quiet", "--cached", "HEAD", "--", rel).returncode == 0)


def load_ipip5_targets(path):
    """CSN1..CSN10 answers (int64, shape (1600, 10)) of the IPIP-5 test people, rows in test order.

    Raises PermissionError until ipip5-predictions-manifest.json is committed (tracked by git and
    unchanged relative to HEAD). This module never creates that file.
    """
    if not predictions_committed():
        raise PermissionError(f"{PREDICTIONS_MANIFEST.name} is not committed and unchanged at HEAD; "
                              "IPIP-5 targets stay closed")
    indices, drawn, eligible = select_ipip5_rows(path)
    verify_selection(path, indices, drawn, eligible)
    return _read_answers(path, indices[:TEST_ROWS], TARGET)


# --- Reserve block (plan amendment v3.21, H16-G) -------------------------------------------------
# The reserve is indices[TEST_ROWS:] of the same frozen permutation (pinned by index_list_sha256_all).
# v3.21 pre-registers its first RESERVE_ROWS rows: indices[1600:2400]. Targets of the reserve open only
# after ipip5-reserve-predictions-manifest.json is committed (same seal as load_ipip5_targets).
RESERVE_ROWS = 800
RESERVE_PREDICTIONS_MANIFEST = HERE / "ipip5-reserve-predictions-manifest.json"
RESERVE_BLIND_MANIFEST = HERE / "ipip5-reserve-manifest.json"


def first_lottery_pool(path):
    """Archive data-row indices with random.Random(28477).random() < 0.025: the pool IPIP-1..4 are drawn
    from (same rule as ipip5_manifest.first_lottery_pool). Rows are enumerated, no answer is parsed."""
    lottery, pool = random.Random(28477), set()
    with ZipFile(path) as archive, archive.open(MEMBER) as zipped:
        reader = csv_reader(zipped)
        next(reader)
        for index, _ in enumerate(reader):
            if lottery.random() < 0.025:
                pool.add(index)
    return pool


def reserve_indices(indices, start=0, end=RESERVE_ROWS):
    """Archive indices of reserve rows [start, end) (0-based within the reserve), after index-level
    disjointness checks against the 1 600 IPIP-5 test rows. Raises on any violation."""
    if not (0 <= start < end <= RESERVE_ROWS):
        raise ValueError(f"reserve block must lie in 0..{RESERVE_ROWS} (plan v3.21), got [{start}, {end})")
    rows = np.asarray(indices[TEST_ROWS + start:TEST_ROWS + end], dtype=np.int64)
    if len(rows) != end - start or len(set(rows.tolist())) != len(rows):
        raise ValueError("reserve slice is short or has duplicate indices")
    if set(rows.tolist()) & set(np.asarray(indices[:TEST_ROWS]).tolist()):
        raise RuntimeError("reserve indices overlap the 1 600 IPIP-5 test rows")
    return rows


def load_reserve_inputs(path, start=0, end=RESERVE_ROWS):
    """History inputs of reserve rows [start, end) (archive indices indices[1600+start:1600+end]); no CSN
    answers are read. Same return format as load_ipip5_inputs: (inputs, prompts, histories, indices,
    drawn, eligible) with inputs of shape (end - start, 50), NaN in CSN columns 20..29."""
    indices, drawn, eligible = select_ipip5_rows(path)
    verify_selection(path, indices, drawn, eligible)
    rows = reserve_indices(indices, start, end)
    inputs = np.full((len(rows), len(COLUMNS)), np.nan, dtype=np.float64)
    inputs[:, HISTORY] = _read_answers(path, rows, HISTORY)
    prompts, histories = _prompts_and_histories(path)
    return inputs, prompts, histories, indices, drawn, eligible


def load_reserve_targets(path, start=0, end=RESERVE_ROWS):
    """CSN1..CSN10 answers (int64, shape (end - start, 10)) of reserve rows [start, end).

    Raises PermissionError until ipip5-reserve-predictions-manifest.json is committed (tracked by git and
    unchanged relative to HEAD). This module never creates that file.
    """
    if not predictions_committed(RESERVE_PREDICTIONS_MANIFEST):
        raise PermissionError(f"{RESERVE_PREDICTIONS_MANIFEST.name} is not committed and unchanged at HEAD; "
                              "reserve targets stay closed")
    indices, drawn, eligible = select_ipip5_rows(path)
    verify_selection(path, indices, drawn, eligible)
    return _read_answers(path, reserve_indices(indices, start, end), TARGET)


def reserve_blind_manifest(path):
    """Counts and index hashes of the v3.21 reserve block; no answer is read (select_ipip5_rows parses
    only the validity filter, as for the frozen IPIP-5 manifest). Index-level checks: disjoint from the
    1 600 test rows and from the first-lottery pool that IPIP-1..4 are drawn from."""
    indices, drawn, eligible = select_ipip5_rows(path)
    checks = verify_selection(path, indices, drawn, eligible)
    rows = reserve_indices(indices, 0, RESERVE_ROWS)
    pool = first_lottery_pool(path)
    overlap_pool = int(sum(int(i) in pool for i in rows))
    overlap_test = len(set(rows.tolist()) & set(np.asarray(indices[:TEST_ROWS]).tolist()))
    if overlap_pool or overlap_test:
        raise RuntimeError("reserve indices overlap IPIP-1..4 pool or IPIP-5 test rows")
    return {
        "block": "IPIP-5 reserve (plan v3.21, H16-G)",
        "plan": "input/ideas/text-vs-cohort-plan-v3.21.md",
        "answers_seen": False,
        "targets_seen": False,
        "selection": "indices[1600:2400] of the frozen ipip5_access permutation (default_rng(50506))",
        "frozen_manifest_checks": checks,
        "eligible_rows": eligible,
        "reserve_rows_total": eligible - TEST_ROWS,
        "reserve_rows_used": RESERVE_ROWS,
        "index_list_sha256_reserve800": index_digest(rows),
        "index_list_sha256_reserve800_block_0_400": index_digest(rows[:400]),
        "index_list_sha256_reserve800_block_400_800": index_digest(rows[400:]),
        "hash_convention": "sha256(','.join(str(i))) over 0-based data-row indices, permutation order",
        "index_overlap_with_ipip5_test1600": overlap_test,
        "first_lottery_pool_size": len(pool),
        "index_overlap_with_first_lottery_pool_ipip1_4": overlap_pool,
        "seal": f"{RESERVE_PREDICTIONS_MANIFEST.name} must be committed before load_reserve_targets opens",
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Write the blind (index-hash only) manifest of the v3.21 reserve.")
    parser.add_argument("--reserve-manifest", action="store_true", required=True)
    parser.add_argument("--archive", type=Path, default=HERE.parents[3] / "work" / "adapter-evidence" / "ipip50.zip")
    args = parser.parse_args()
    text = json.dumps(reserve_blind_manifest(args.archive), indent=2, allow_nan=False) + "\n"
    with RESERVE_BLIND_MANIFEST.open("x") as output:
        output.write(text)
    print(text, end="")
