"""Independent evaluation on a fixed random sample from the public IPIP-50 archive."""

import argparse
import csv
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from adapter_identity_lora import evaluate, frozen_projection, response_prompts
from adapter_identity_qwen_probe import feature_digest


POSITIVE = {"EXT": (1, 3, 5, 7, 9), "AGR": (2, 4, 6, 8, 9, 10), "CSN": (1, 3, 5, 7, 9, 10),
            "EST": (2, 4), "OPN": (1, 3, 5, 7, 8, 9, 10)}
PREFIX = "IPIP-FFM-data-8Nov2018/"


def load_ipip(path, offset=0):
    columns = [f"{name}{i}" for name in POSITIVE for i in range(1, 11)]
    source_rows = []
    lottery = random.Random(28477)
    attempted = 0
    with ZipFile(path) as archive:
        code = dict(line.split("\t", 1) for line in archive.read(PREFIX + "codebook.txt").decode().splitlines() if "\t" in line)
        prompts = [code[item] for item in columns]
        with archive.open(PREFIX + "data-final.csv") as zipped:
            reader = csv.reader(io.TextIOWrapper(zipped, encoding="utf-8-sig", newline=""), delimiter="\t")
            header = next(reader)
            pos = [header.index(name) for name in columns]
            ipc = header.index("IPC")
            for row in reader:
                if lottery.random() >= 0.025:
                    continue
                attempted += 1
                if len(row) <= ipc or row[ipc] != "1":
                    continue
                answers = [row[i] for i in pos]
                if all(value in ("1", "2", "3", "4", "5") for value in answers):
                    source_rows.append([int(value) for value in answers])
    order = np.random.default_rng(99860).permutation(len(source_rows))
    data = np.asarray(source_rows, dtype=np.int64)[order[offset:offset + 3600]]
    if data.shape != (3600, 50):
        raise ValueError(f"Insufficient complete response rows: {len(source_rows)}")
    directions = {name: np.isin(np.arange(1, 11), keys) for name, keys in POSITIVE.items()}
    histories = []
    for blocks, start in ((["EXT", "AGR"], 0), (["EST", "OPN"], 30)):
        groups = [10 * i + np.flatnonzero(directions[name] == direction)
                  for i, name in enumerate(blocks) for direction in (False, True)]
        histories.append((np.arange(start, start + 20), groups))
    return data[:2000], data[2000:], prompts, histories, attempted, len(source_rows)


def load_ipip5(path):
    """Confirmatory IPIP-5 block, exactly as in plan v3 section 6 (task 0').

    WARNING: do not use for predictions; see ipip5_access. This function returns the CSN target
    columns together with the history columns. Forecasting code must use
    ipip5_access.load_ipip5_inputs (histories only) and ipip5_access.load_ipip5_targets (CSN,
    available only after ipip5-predictions-manifest.json is committed). The code below is frozen.

    Row index = 0-based position of the data row in data-final.csv after the header.
    1. random.Random(28477) is drawn once for every row, in archive order (as in load_ipip).
    2. random.Random(50505) is drawn exactly once for every row whose first draw is >= 0.025,
       in archive order, before any filter; the row is selected when that draw is < 0.01.
    3. Filters on selected rows: IPC == 1 and all 50 answers in 1..5 (same code as load_ipip).
    4. Order: np.random.default_rng(50506).permutation over eligible rows; first 1600 are test.

    Returns (test, prompts, histories, indices, drawn, eligible): test is the (1600, 50) answer
    matrix, prompts and histories have the load_ipip format (E+A -> C, ES+O -> C), indices are
    the archive row indices of all eligible rows in permutation order (indices[:1600] = test),
    drawn is the number of rows that passed the second lottery and eligible the number left
    after the filters. Answers must stay local and must not be printed or aggregated.
    """
    columns = [f"{name}{i}" for name in POSITIVE for i in range(1, 11)]
    source_rows, source_index = [], []
    first = random.Random(28477)
    second = random.Random(50505)
    drawn = 0
    with ZipFile(path) as archive:
        code = dict(line.split("\t", 1) for line in archive.read(PREFIX + "codebook.txt").decode().splitlines() if "\t" in line)
        prompts = [code[item] for item in columns]
        with archive.open(PREFIX + "data-final.csv") as zipped:
            reader = csv.reader(io.TextIOWrapper(zipped, encoding="utf-8-sig", newline=""), delimiter="\t")
            header = next(reader)
            pos = [header.index(name) for name in columns]
            ipc = header.index("IPC")
            for index, row in enumerate(reader):
                if first.random() < 0.025:
                    continue
                if second.random() >= 0.01:
                    continue
                drawn += 1
                if len(row) <= ipc or row[ipc] != "1":
                    continue
                answers = [row[i] for i in pos]
                if all(value in ("1", "2", "3", "4", "5") for value in answers):
                    source_rows.append([int(value) for value in answers])
                    source_index.append(index)
    if len(source_rows) < 1600:
        raise ValueError(f"Insufficient complete response rows: {len(source_rows)}")
    order = np.random.default_rng(50506).permutation(len(source_rows))
    indices = np.asarray(source_index, dtype=np.int64)[order]
    test = np.asarray(source_rows, dtype=np.int64)[order[:1600]]
    directions = {name: np.isin(np.arange(1, 11), keys) for name, keys in POSITIVE.items()}
    histories = []
    for blocks, start in ((["EXT", "AGR"], 0), (["EST", "OPN"], 30)):
        groups = [10 * i + np.flatnonzero(directions[name] == direction)
                  for i, name in enumerate(blocks) for direction in (False, True)]
        histories.append((np.arange(start, start + 20), groups))
    return test, prompts, histories, indices, drawn, len(source_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", nargs="+", type=Path)
    parser.add_argument("--offset", type=int, choices=(0, 3600), default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, test, statements, sources, attempted, eligible = load_ipip(args.archive, offset=args.offset)
    result = {"attempted_rows": attempted, "eligible_rows": eligible, "train": len(train), "test": len(test),
              "archive_sha256": feature_digest(args.archive), "offset": args.offset, "models": {}}
    for model in args.model:
        run = evaluate(train, test, *frozen_projection(model, response_prompts(statements)),
                       sources=sources, target=np.arange(20, 30))
        run["weights_sha256"] = feature_digest(model / "model.safetensors")
        result["models"][model.name] = run
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
