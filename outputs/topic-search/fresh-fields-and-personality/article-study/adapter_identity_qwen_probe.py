"""Fit a per-person linear response head on frozen public-item Qwen features."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold

from adapter_identity_audit import (
    SOURCE_DOMAINS, TARGET_DOMAIN, DOMAINS, histogram, history_columns,
    load_brockbank, load_closed_excluded, shuffle_within_key, summary,
)
from brockbank2025_audit import SCALE_SOURCE, read_csv, read_pinned_archive


PENALTIES = (0.03, 0.1, 0.3, 1, 3, 10)


def feature_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_features(archive, reader, model):
    files = read_pinned_archive(archive, (SCALE_SOURCE,))
    questions = {
        int(row["scale_id"]): " ".join(row["scale_text"].split())
        for row in read_csv(files[SCALE_SOURCE])
        if row["scale_id"].isdigit() and 20 <= int(row["scale_id"]) <= 63
    }
    prefix = "The following statement is from the Big Five Inventory. Rate the statement from strongly disagree to strongly agree. "
    prompts = [prefix + questions[i] for i in range(20, 64)]
    raw = subprocess.run(
        [str(reader.resolve()), str(model.resolve())],
        input=("\n".join(prompts) + "\n").encode(), capture_output=True, check=True
    ).stdout
    size = int(np.frombuffer(raw[:4], dtype="<i4")[0])
    records = np.frombuffer(raw[4:], dtype=np.dtype([("tokens", "<i4"), ("vector", "<f4", (size,))]))
    assert len(records) == 44
    return records["vector"]


def kernel_tables(features, source, target):
    observed = features[source]
    center = observed.mean(axis=0)
    observed = observed - center
    requested = features[target] - center
    return observed @ observed.T, observed @ requested.T


def run(train, dev, features):
    signed_target = np.array(DOMAINS[TARGET_DOMAIN])
    target = np.abs(signed_target) - 1
    histories = [history_columns(d) for d in SOURCE_DOMAINS]
    style = np.hstack([histogram(dev[:, s]) for s, _ in histories])
    left, right = np.split(np.random.default_rng(8149).permutation(len(dev)), 2)
    i, j = linear_sum_assignment(cdist(style[left], style[right], metric="cityblock"))
    u, v = left[i], right[j]
    diff = dev[u][:, target] - dev[v][:, target]
    rng = np.random.default_rng(1974)
    original, control, penalties, exact_losses = [], [], [], []

    for source, groups in histories:
        gram, cross = kernel_tables(features, source, target)
        maps = [np.linalg.solve(gram + np.eye(len(source)) * scale, cross) for scale in PENALTIES]
        errors = np.zeros(len(maps))
        for fit, hold in KFold(5, shuffle=True, random_state=1221).split(train):
            means = train[fit].mean(axis=0)
            known = train[hold][:, source] - means[source]
            for idx, matrix in enumerate(maps):
                pred = means[target] + known @ matrix
                errors[idx] += np.square(pred - train[hold][:, target]).sum()
        best_idx = errors.argmin()
        penalties.append(PENALTIES[best_idx])
        selected_map = maps[best_idx]
        means = train.mean(axis=0)
        raw = means[target] + (dev[:, source] - means[source]) @ selected_map
        placebo = means[target] + np.mean([
            (shuffle_within_key(dev[:, source], groups, rng) - means[source]) @ selected_map
            for _ in range(32)
        ], axis=0)
        exact_losses.append([np.mean(np.square(dev[:, target] - pred)) for pred in (raw, placebo)])
        original.append(np.mean((raw[u] - raw[v]) * diff, axis=1))
        control.append(np.mean((placebo[u] - placebo[v]) * diff, axis=1))

    original, control = np.column_stack(original), np.column_stack(control)
    indices = np.random.default_rng(42).integers(len(u), size=(10000, len(u)))
    return {
        "pairs": len(u),
        "fitted_lambda": penalties,
        "pair_mse_raw": np.mean(exact_losses, axis=0).tolist(),
        "original": summary(original, indices),
        "history_shuffled": summary(control, indices),
        "increment_over_shuffle": summary(original - control, indices),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--features", type=Path, help="Reuse public-item embeddings from a previous run.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    args = parser.parse_args()
    features = (extract_features(args.external, args.reader, args.model) if args.features is None
                else np.load(args.features, allow_pickle=False))
    digest = hashlib.sha256(features.tobytes()).hexdigest()
    features = features.astype(float)
    assert features.shape[0] == 44
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    twin, _ = load_closed_excluded(args.source)
    d = {
        "scope": "Development only. Frozen Qwen3.5 4B Q4 last-token activations of the 44 public BFI items, with no person responses in the LLM prompt. A separate ridge response head per person is fitted analytically; no Transformer weights change.",
        "locked_outcomes_evaluated": False,
        "features_sha256": digest,
        "model_sha256": feature_digest(args.model),
        "reader_sha256": feature_digest(args.reader),
        "twin": run(*twin, features),
        "brockbank": run(*load_brockbank(args.external), features),
    }
    args.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n", encoding="utf-8")
