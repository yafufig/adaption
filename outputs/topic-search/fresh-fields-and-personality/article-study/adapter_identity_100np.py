"""Evaluate the 100NP retest after excluding the exact HEXACO respondent overlap."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
import rdata
import torch
from rdata.conversion._conversion import DEFAULT_CLASS_MAP

from adapter_identity_lora import evaluate, frozen_projection, response_prompts
from adapter_identity_qwen_probe import feature_digest


ANCHORS = {
    "E": ("Enjoy social gatherings", "Talking with others energizes me", "Like most people"),
    "A": ("Trust others", "Love to help others", "Accept people as they are"),
    "N": ("Get irritated easily", "Worry about what people think of me", "Often feel blue"),
    "O": ("Love to learn new things", "Have a rich vocabulary", "Like to solve complex problems"),
    "C": ("Work hard", "Keep my promises", "Continue until everything is perfect"),
}


def load_cohort(path):
    # Author data frames include matrix columns; converting to dictionaries
    # preserves those columns without asking pandas to coerce them into series.
    def frame(values, _attributes):
        return dict(values)

    with catch_warnings():
        simplefilter("ignore", category=UserWarning)
        data = rdata.read_rda(path, constructor_dict={**DEFAULT_CLASS_MAP, "data.frame": frame})
    participants = data["PID"]
    prior = data["hexPlusPID"]
    positions = {pid: i for i, pid in enumerate(participants)}
    if len(positions) != 871 or len(set(prior)) != 416 or not set(prior) <= positions.keys():
        raise ValueError("Unexpected repeat panel or HEXACO overlap")
    overlap = np.array([positions[pid] for pid in prior])
    linkage = []
    for wave in (1, 2):
        all_rows, prior_rows = data[f"t{wave}_263"], data[f"extra15_t{wave}"]
        shared = sorted(all_rows.keys() & prior_rows.keys())
        all_values = np.column_stack([all_rows[item] for item in shared])[overlap]
        prior_values = np.column_stack([prior_rows[item] for item in shared])
        if len(shared) != 6 or not np.array_equal(all_values, prior_values, equal_nan=True):
            raise ValueError("PID order did not reproduce the known overlapping responses")
        linkage.append(int(np.isfinite(all_values).sum()))
    faces = data["bf_raw"]
    domain_map = defaultdict(set)
    for row, facet in enumerate(faces["Facet"]):
        if isinstance(facet, str) and facet and facet[0] in ANCHORS:
            for name, items in faces.items():
                if name.startswith("Item") and isinstance(items[row], str) and items[row]:
                    domain_map[items[row]].add(facet[0])
    first, second = data["t1_263"], data["t2_263"]
    if list(first) != list(second) or len(first) != 263:
        raise ValueError("Question order differs across the retest waves")
    items = list(first)
    valid = np.flatnonzero(~np.isin(np.arange(len(participants)), overlap))
    order = np.random.default_rng(76349).permutation(valid)
    t1 = np.ma.column_stack(tuple(first.values()))[order].astype(float)
    t2 = np.ma.column_stack(tuple(second.values()))[order].astype(float)
    t1 = np.asarray(np.ma.filled(t1, np.nan), dtype=float)
    t2 = np.asarray(np.ma.filled(t2, np.nan), dtype=float)
    t1[~np.isin(t1, range(1, 7))] = np.nan
    t2[~np.isin(t2, range(1, 7))] = np.nan
    selected, directions = {}, {}
    for domain, anchors in ANCHORS.items():
        columns = np.array([i for i, item in enumerate(items) if domain_map[item] == {domain}])
        refs = {items.index(item) for item in anchors}
        signs = {}
        for column in columns:
            outcome = t2 if domain == "C" else t1
            if np.isfinite(outcome[:200, column]).mean() < 0.95:
                continue
            ratings = t1[:200, column]
            references = t1[:200, sorted(refs - {column})]
            usable = np.isfinite(ratings) & np.isfinite(references).all(axis=1)
            score = np.corrcoef(ratings[usable], references[usable].mean(axis=1))[0, 1]
            if np.abs(score) >= 0.15:
                signs[column] = int(np.sign(score))
        selected[domain] = list(signs)
        directions.update(signs)
    if len(selected["C"]) < 8:
        raise ValueError("Insufficient covered target items")
    retained = sum(selected.values(), [])
    sources = []
    for domains in ("EA", "NO"):
        columns = sum((selected[d] for d in domains), [])
        groups = [np.array([columns.index(i) for i in selected[d] if directions[i] == sign], dtype=int)
                  for d in domains for sign in (-1, 1)]
        if len(columns) < 12 or sum(len(group) for group in groups if len(group) > 1) < 8:
            raise ValueError(f"Too few exchangeable items in history {domains}")
        sources.append((np.array([retained.index(i) for i in columns]), [g for g in groups if len(g)]))
    target = np.array([retained.index(i) for i in selected["C"]])
    t1, t2 = t1[:, retained], t2[:, retained]
    observed = np.isfinite(t1).all(axis=1) & np.isfinite(t2[:, target]).all(axis=1)
    t1 = np.where(t1 <= 3, t1, t1 - 1)
    t2 = 1 + (t2 - 1) * 0.8
    cohort_info = {"excluded_hexaco": len(overlap), "linked_ratings": linkage,
                   "complete_train": int(observed[:200].sum()), "complete_test": int(observed[200:].sum()),
                   "source_items": [len(columns) for columns, _ in sources], "target_items": len(target),
                   "items_by_domain": {d: len(items) for d, items in selected.items()}}
    if min(cohort_info["complete_train"], cohort_info["complete_test"]) < 150:
        raise ValueError(f"Too few complete rerating panels: {cohort_info}")
    return (
        t1[:200][observed[:200]].astype(int), t1[200:][observed[200:]].astype(int),
        t2[:200][observed[:200]], t2[200:][observed[200:]],
        sources, target, [items[i] for i in retained], cohort_info,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, test, t2_train, t2_test, sources, target, items, info = load_cohort(args.archive)
    result = {"cohort": info, "archive_sha256": feature_digest(args.archive), "models": {}}
    for model in args.model:
        run = evaluate(train, test, *frozen_projection(model, response_prompts(items)),
                       sources=sources, target=target, train_outcomes=t2_train, dev_outcomes=t2_test)
        run["weights_sha256"] = feature_digest(model / "model.safetensors")
        result["models"][model.name] = run
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
