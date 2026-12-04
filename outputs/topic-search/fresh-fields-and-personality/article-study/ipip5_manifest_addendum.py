"""Addendum to the frozen IPIP-5 blind manifest (plan v3 section 6, task 0'; quality review).

ipip5-manifest.json is frozen and not touched. This script writes ipip5-manifest-addendum.json
(mode "x") with counts, hashes and metadata only. No answer, mean, distribution or other
aggregate of IPIP-5 responses is printed or written; answers stay in process memory and are used
only for equality checks, Hamming counts and one hash commitment.

Assumptions (stated and checked in code):
- the IPIP-5 selection in ipip5_access.select_ipip5_rows is identical to the frozen
  adapter_identity_ipip.load_ipip5 (indices, counts and answer columns are compared in memory);
- the docstring-only edit of load_ipip5 does not change its code (AST without docstrings is
  compared with the blob committed at the manifest's git_head);
- IPIP-1..4 are load_ipip offsets 0, 3600, 7200, 10800 (train = first 2000, test = next 1600);
  "IPIP-4 training" = load_ipip(offset=10800)[0], the 2000 people the R5/R7 rivals are fit on.
"""

import argparse
import ast
import csv
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import ipip5_access as access


HERE = Path(__file__).resolve().parent
REPO = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, check=True,
                           capture_output=True, text=True).stdout.strip())
OFFSETS = {"ipip1": 0, "ipip2": 3600, "ipip3": 7200, "ipip4": 10800}
EAC = np.arange(0, 30)    # EXT1..10, AGR1..10, CSN1..10 (load_ipip order)
CEO = np.arange(20, 50)   # CSN1..10, EST1..10, OPN1..10 (load_ipip order)


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True, text=True).stdout


def member_facts(path):
    """Streamed SHA-256, size, CRC and physical line count of data-final.csv; record count and
    dialect of the loader's csv parser. Nothing is extracted to disk."""
    digest, size, newlines = hashlib.sha256(), 0, 0
    with ZipFile(path) as archive:
        info = archive.getinfo(access.MEMBER)
        with archive.open(access.MEMBER) as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
                size += len(chunk)
                newlines += chunk.count(b"\n")
        with archive.open(access.MEMBER) as stream:
            reader = access.csv_reader(stream)
            header = next(reader)
            records = sum(1 for _ in reader)
            d = reader.dialect
    dialect = {"call": "csv.reader(io.TextIOWrapper(member, encoding='utf-8-sig', newline=''), delimiter='\\t')",
               "base_dialect": "excel", "delimiter": d.delimiter, "quotechar": d.quotechar,
               "doublequote": d.doublequote, "escapechar": d.escapechar, "skipinitialspace": d.skipinitialspace,
               "quoting": {csv.QUOTE_MINIMAL: "QUOTE_MINIMAL"}.get(d.quoting, int(d.quoting)),
               "strict": d.strict, "encoding": "utf-8-sig", "newline": ""}
    return {"member": access.MEMBER, "member_sha256": digest.hexdigest(), "member_bytes": size,
            "member_bytes_zipinfo": info.file_size, "member_crc32": f"{info.CRC:08x}",
            "physical_lf_count": newlines, "header_fields": len(header), "data_records": records,
            "csv_dialect": dialect}


def code_without_docstrings(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def as_bytes_set(matrix):
    return {row.tobytes() for row in np.ascontiguousarray(matrix, dtype=np.uint8)}


def people_with_match(test, reference):
    ref = as_bytes_set(reference)
    return {k for k, row in enumerate(np.ascontiguousarray(test, dtype=np.uint8)) if row.tobytes() in ref}


def people_within_hamming(test, reference, radius=2, chunk=64):
    test, reference = np.asarray(test, dtype=np.uint8), np.asarray(reference, dtype=np.uint8)
    hits = set()
    for start in range(0, len(test), chunk):
        block = test[start:start + chunk]
        distance = (block[:, None, :] != reference[None, :, :]).sum(axis=2)
        hits |= {start + int(k) for k in np.flatnonzero(distance.min(axis=1) <= radius)}
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REPO / "work/adapter-evidence/ipip50.zip")
    parser.add_argument("--output", type=Path, default=HERE / "ipip5-manifest-addendum.json")
    args = parser.parse_args()

    frozen = json.loads(access.FROZEN_MANIFEST.read_text())
    inputs_json = json.loads((REPO / "tools/inputs.json").read_text())["ipip"]
    archive_sha = access.sha256_file(args.archive)
    if not (archive_sha == frozen["archive_sha256"] == inputs_json["sha256"]):
        raise RuntimeError("archive SHA-256 mismatch")

    # --- selection: new access layer vs frozen manifest vs frozen loader ---
    indices, drawn, eligible = access.select_ipip5_rows(args.archive)
    checks = access.verify_selection(args.archive, indices, drawn, eligible)
    import adapter_identity_ipip as frozen_loader   # heavy imports (torch) only in this script
    if frozen_loader.POSITIVE != access.POSITIVE or frozen_loader.PREFIX != access.PREFIX:
        raise RuntimeError("constants differ between adapter_identity_ipip and ipip5_access")
    ref_test, ref_prompts, ref_hist, ref_indices, ref_drawn, ref_eligible = frozen_loader.load_ipip5(args.archive)
    inputs, prompts, histories, in_indices, *_ = access.load_ipip5_inputs(args.archive)
    test = access._read_answers(args.archive, indices[:access.TEST_ROWS], np.arange(50))
    targets = test[:, access.TARGET]
    equivalence = {
        "indices_equal_frozen_load_ipip5": bool(np.array_equal(indices, ref_indices) and np.array_equal(in_indices, ref_indices)),
        "counts_equal_frozen_load_ipip5": bool(drawn == ref_drawn and eligible == ref_eligible),
        "answers_equal_frozen_load_ipip5": bool(np.array_equal(test, ref_test)),
        "inputs_history_columns_equal_frozen": bool(np.array_equal(inputs[:, access.HISTORY], ref_test[:, access.HISTORY])),
        "inputs_target_columns_all_nan": bool(np.isnan(inputs[:, access.TARGET]).all()),
        "prompts_equal_frozen": prompts == ref_prompts,
        "histories_equal_frozen": all(np.array_equal(a[0], b[0]) and all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))
                                      for a, b in zip(histories, ref_hist)),
        "targets_guard_raises_without_committed_predictions_manifest": not access.predictions_committed(),
    }
    del ref_test, inputs
    if not all(equivalence.values()):
        raise RuntimeError(f"equivalence check failed: {equivalence}")

    # --- frozen loader file: docstring-only change ---
    loader = HERE / "adapter_identity_ipip.py"
    loader_rel = loader.relative_to(REPO).as_posix()
    frozen_source = git("show", f"{frozen['git_head']}:{loader_rel}")
    if hashlib.sha256(frozen_source.encode()).hexdigest() != frozen["loader_sha256"]:
        raise RuntimeError("loader blob at git_head does not match the frozen loader_sha256")
    loader_change = {
        "frozen_loader_sha256": frozen["loader_sha256"],
        "current_loader_sha256": access.sha256_file(loader),
        "change": "docstring of load_ipip5 only (warning: do not use for predictions; see ipip5_access)",
        "ast_without_docstrings_sha256_frozen": code_without_docstrings(frozen_source),
        "ast_without_docstrings_sha256_current": code_without_docstrings(loader.read_text()),
    }
    if loader_change["ast_without_docstrings_sha256_frozen"] != loader_change["ast_without_docstrings_sha256_current"]:
        raise RuntimeError("adapter_identity_ipip.py code changed beyond docstrings")

    # --- blind duplicate counters ---
    blocks = {}
    for name, offset in OFFSETS.items():
        train, held, *_ = frozen_loader.load_ipip(args.archive, offset=offset)
        blocks[name] = (train, held)
    ipip4_train = blocks["ipip4"][0]
    all_blocks = np.concatenate([np.concatenate(pair) for pair in blocks.values()])
    exact50_train4 = people_with_match(test, ipip4_train)
    eac_train4 = people_with_match(test[:, EAC], ipip4_train[:, EAC])
    ceo_train4 = people_with_match(test[:, CEO], ipip4_train[:, CEO])
    exact50_all = people_with_match(test, all_blocks)
    counters = {
        "reference_sets": {"ipip4_train": "load_ipip(offset=10800)[0], 2000 people",
                           "ipip1_4_all": "load_ipip offsets 0/3600/7200/10800, train+test, 4 x 3600 = 14400 people"},
        "test_people": int(len(test)),
        "exact_50_match_ipip4_train_people": len(exact50_train4),
        "exact_30_match_EXT_AGR_CSN_ipip4_train_people": len(eac_train4),
        "exact_30_match_EST_OPN_CSN_ipip4_train_people": len(ceo_train4),
        "hamming_le2_50items_ipip4_train_people": len(people_within_hamming(test, ipip4_train)),
        "hamming_le2_50items_ipip1_4_all_people": len(people_within_hamming(test, all_blocks)),
        "exact_50_match_ipip1_4_all_people": len(exact50_all),
        "note": "people counts (test persons with at least one partner); Hamming distance <= 2 includes exact matches",
    }
    sensitivity = {
        "S_dup_a": {"rule": "exclude if the 50-vector or either 30-vector (EXT+AGR+CSN, EST+OPN+CSN) equals that of any IPIP-4 training person",
                    "excluded_people": len(exact50_train4 | eac_train4 | ceo_train4)},
        "S_dup_b": {"rule": "exclude if the 50-vector equals that of any IPIP-1..4 person (train+test)",
                    "excluded_people": len(exact50_all)},
    }
    commitment = hashlib.sha256(np.ascontiguousarray(targets, dtype=np.uint8).tobytes()).hexdigest()
    del test, targets, blocks, ipip4_train, all_blocks

    addendum = {
        "addendum_to": "ipip5-manifest.json",
        "frozen_manifest_sha256": access.sha256_file(access.FROZEN_MANIFEST),
        "plan": "input/ideas/text-vs-cohort-plan-v3.md#6",
        "answers_seen": False,
        "date": datetime.date.today().isoformat(),
        "git_head": git("rev-parse", "HEAD").strip(),
        "git_status_porcelain_article_study": git("status", "--porcelain", "--", ".").splitlines(),
        "addendum_script_sha256": access.sha256_file(Path(__file__).resolve()),
        "access_module_sha256": access.sha256_file(HERE / "ipip5_access.py"),
        "software": {"python": platform.python_version(), "python_full": sys.version, "numpy": np.__version__},
        "source": {"archive_sha256": archive_sha, "url": inputs_json["url"], "inputs_json_key": "ipip",
                   "inputs_json_path": "tools/inputs.json", "terms": inputs_json.get("source")},
        "data_file": member_facts(args.archive),
        "git_worktree_dirty_explanation": (
            "At manifest time (HEAD 019a8c3) the article-study folder held files not yet committed, at least "
            "ipip5_manifest.py (committed in b634c4b) and synthetic_control.py (committed in 286db59); the exact "
            "set was not recorded. The loader was clean: adapter_identity_ipip.py had SHA-256 e487762445f2... = the "
            "blob at 019a8c3, and the manifest script's recorded SHA-256 a9a3018c799d... = the blob committed in b634c4b."),
        "hash_convention": {
            "digest": "SHA-256, lowercase hexadecimal",
            "row_index": "0-based position of the data record in data-final.csv as read by the csv dialect below; the header record is not counted",
            "index_list": "SHA-256 of the ASCII bytes of ','.join(str(i) for i in indices): decimal integers without sign, leading zeros or spaces, separated by a single comma (0x2C), no brackets, no trailing comma, no trailing newline",
            "index_list_order_permutation": "indices in np.random.default_rng(50506).permutation order (as in the frozen manifest)",
            "index_list_order_sorted": "the same indices sorted ascending",
            "vector_50": "SHA-256 of 50 bytes: answers as np.uint8 in load_ipip column order EXT1..10, AGR1..10, CSN1..10, EST1..10, OPN1..10",
            "vector_30": "exact equality of 30 np.uint8 bytes, columns 0..29 (EXT, AGR, CSN) or 20..49 (CSN, EST, OPN) in load_ipip order",
            "target_commitment": "SHA-256 of np.ascontiguousarray(T, dtype=np.uint8).tobytes(), T = (1600, 10) CSN1..CSN10 answers, rows in test (permutation) order, C order, 16000 bytes, no salt, no header",
        },
        "selection_check_against_frozen_manifest": checks,
        "index_list_sha256": {
            "test1600_permutation_order": access.index_digest(indices[:access.TEST_ROWS]),
            "all_permutation_order": access.index_digest(indices),
            "test1600_sorted": access.index_digest(np.sort(indices[:access.TEST_ROWS])),
            "all_sorted": access.index_digest(np.sort(indices)),
            "eligible_rows": int(len(indices)),
        },
        "access_layer_equivalence": equivalence,
        "loader_file": loader_change,
        "blind_duplicate_counters": counters,
        "sensitivity_rules_excluded_counts": sensitivity,
        "target_commitment_sha256_1600x10_uint8": commitment,
    }
    text = json.dumps(addendum, indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as output:
        output.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
