"""Screen a matched-person test with two disjoint BFI histories, using train/dev only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from brockbank2025_audit import ANSWERS, SCORES, group_rows, participant_splits, read_csv, read_pinned_archive
from view_pilot import DOMAINS, split


SOURCE_DOMAINS = ((0, 1), (3, 4))
TARGET_DOMAIN = 2
BOOTSTRAP_DRAWS = 10_000
SHUFFLE_REPLICATES = 32
RESIDUAL_WEIGHTS = np.arange(0, 2.5, 0.5)


def load_closed_excluded(path):
    return load_twin_partition(path, "validation")


def load_twin_partition(path, evaluation):
    if evaluation not in ("validation", "test"):
        raise ValueError(f"Unknown Twin evaluation split: {evaluation}")
    observed = {"train": [], evaluation: []}
    ids = {name: [] for name in observed}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = hashlib.sha256(f"Twin-2K-500:{row['pid']}".encode()).hexdigest()[:20]
            partition = split(key)
            if partition in observed:
                observed[partition].append([int(row[f"QID25_{i}"]) for i in range(1, 45)])
                ids[partition].append(row["pid"])
    train, dev = (np.array(observed[name]) for name in observed)
    assert train.shape == (1655, 44) and dev.shape == (208 if evaluation == "validation" else 195, 44)
    assert all(((1 <= a) & (a <= 5)).all() for a in (train, dev))
    return (train, dev), (ids["train"], ids[evaluation])


def load_repeat_choices(source, ids):
    allowed = set(ids[0]) | set(ids[1])
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = sorted(name for name in reader.fieldnames if name.startswith("QID9_"))
        assert len(columns) == 40
        rows = {r["pid"]: [int(r[key]) - 1 for key in columns]
                for r in reader if r["pid"] in allowed}
    arrays = tuple(np.array([rows[key] for key in members]) for members in ids)
    assert all(((a == 0) | (a == 1)).all() for a in arrays)
    return arrays


def load_brockbank(path):
    files = read_pinned_archive(path, (ANSWERS, SCORES))
    partitions = participant_splits(group_rows(read_csv(files[ANSWERS])))
    fit, dev = (partitions[split] for split in ("development_fit", "development_validate"))
    allowed = set(fit) | set(dev)
    observed = {person: {} for person in allowed}
    for row in read_csv(files[SCORES]):
        person = row["subjectID"]
        if person in allowed and row["scaleCategory"] == "personality":
            observed[person][int(row["scaleID"]) - 19] = float(row["response"])
    arrays = tuple(np.array([[observed[p][i] for i in range(1, 45)] for p in s]) for s in (fit, dev))
    assert tuple(a.shape for a in arrays) == ((112, 44), (38, 44))
    assert all(((0 <= a) & (a <= 100)).all() for a in arrays)
    return tuple(1 + a / 25 for a in arrays)


def history_columns(domains):
    items = np.concatenate([DOMAINS[d] for d in domains])
    groups = []
    start = 0
    for domain in domains:
        keys = np.asarray(DOMAINS[domain])
        for direction in (1, -1):
            groups.append(start + np.flatnonzero(np.sign(keys) == direction))
        start += len(keys)
    return np.abs(items) - 1, groups


def histogram(values):
    bins = np.clip(np.floor(values + 0.5).astype(int), 1, 5)
    return np.stack([(bins == key).mean(axis=1) for key in range(1, 6)], axis=1)


def shuffle_within_key(values, groups, rng):
    shuffled = values.copy()
    for cols in groups:
        counts = np.sort(values[:, cols], axis=1)
        permutation = np.argsort(rng.random((len(values), len(cols))), axis=1)
        shuffled[:, cols] = np.take_along_axis(counts, permutation, axis=1)
        assert np.array_equal(np.sort(shuffled[:, cols], axis=1), counts)
    return shuffled


def predict(fit_features, dev_features, target):
    scale = StandardScaler().fit(fit_features)
    model = Ridge(alpha=30).fit(scale.transform(fit_features), target)
    return model.predict(scale.transform(dev_features))


def grouped_histograms(values, groups):
    return np.hstack([histogram(values[:, g]) for g in groups])


def three_forecasts(fit, evaluate, target, groups, rng):
    raw = predict(fit, evaluate, target)
    bag = predict(grouped_histograms(fit, groups), grouped_histograms(evaluate, groups), target)
    scrambled = np.mean([
        predict(shuffle_within_key(fit, groups, rng), shuffle_within_key(evaluate, groups, rng), target)
        for _ in range(SHUFFLE_REPLICATES)
    ], axis=0)
    return raw, bag, scrambled


def fit_residual_weight(train, target, groups):
    rng = np.random.default_rng(6259)
    errors = np.zeros(len(RESIDUAL_WEIGHTS))
    for fit, hold in KFold(5, shuffle=True, random_state=1221).split(train):
        raw, bag, scrambled = three_forecasts(train[fit], train[hold], target[fit], groups, rng)
        candidates = bag[None] + RESIDUAL_WEIGHTS[:, None, None] * (raw - scrambled)[None]
        errors += np.square(candidates - target[None, hold]).sum(axis=(1, 2))
    return float(RESIDUAL_WEIGHTS[np.argmin(errors)])


def summary(values, bootstrap):
    # The margin equals swapped minus correctly assigned pair-average MSE.
    by_pair = values.mean(axis=1)
    return {
        "view_A": float(values[:, 0].mean()),
        "view_B": float(values[:, 1].mean()),
        "mean": float(by_pair.mean()),
        "conditional_pair_bootstrap_95_ci": np.quantile(
            by_pair[bootstrap].mean(axis=1), [.025, .975]
        ).tolist(),
        "pairs_positive_in_both_views": int((values > 0).all(axis=1).sum()),
    }


def audit(train, dev, target=None):
    views = [history_columns(domains) for domains in SOURCE_DOMAINS]
    target_items = np.asarray(DOMAINS[TARGET_DOMAIN])
    target_cols = np.abs(target_items) - 1
    assert len(set(np.concatenate([cols for cols, _ in views] + [target_cols]))) == 44
    if target is None:
        y_train = (train[:, target_cols] - 3) * np.sign(target_items)
        y_dev = (dev[:, target_cols] - 3) * np.sign(target_items)
    else:
        y_train, y_dev = target
    styles = np.hstack([histogram(dev[:, cols]) for cols, _ in views])
    left, right = np.split(np.random.default_rng(8149).permutation(len(dev)), 2)
    distances = cdist(styles[left], styles[right], metric="cityblock") / 4
    i, j = linear_sum_assignment(distances)
    u, v = left[i], right[j]
    difference = y_dev[u] - y_dev[v]

    def margin(predictions, remove_person_location=False):
        prediction_delta = predictions[u] - predictions[v]
        observed_delta = difference
        if remove_person_location:
            prediction_delta = prediction_delta - prediction_delta.mean(axis=1, keepdims=True)
            observed_delta = observed_delta - observed_delta.mean(axis=1, keepdims=True)
        return np.mean(prediction_delta * observed_delta, axis=1)

    observed, style_only, scrambled, bag_averages, bag_histograms = [], [], [], [], []
    correction, weights, residual_losses = [], [], []
    centered_original, centered_bag, centered_shuffle = [], [], []
    rng = np.random.default_rng(1974)
    for cols, groups in views:
        a, b = train[:, cols], dev[:, cols]
        raw, bag, shuffle = three_forecasts(a, b, y_train, groups, rng)
        observed.append(margin(raw))
        scrambled.append(margin(shuffle))
        centered_original.append(margin(raw, remove_person_location=True))
        centered_bag.append(margin(bag, remove_person_location=True))
        centered_shuffle.append(margin(shuffle, remove_person_location=True))
        style_only.append(margin(predict(histogram(a), histogram(b), y_train)))
        bag_averages.append(margin(predict(
            np.column_stack([a[:, g].mean(axis=1) for g in groups]),
            np.column_stack([b[:, g].mean(axis=1) for g in groups]), y_train
        )))
        bag_histograms.append(margin(bag))
        weight = fit_residual_weight(a, y_train, groups)
        adjusted = bag + weight * (raw - shuffle)
        weights.append(weight)
        correction.append(margin(adjusted))
        residual_losses.append(np.column_stack([
            np.square(y_dev - raw).mean(axis=1), np.square(y_dev - adjusted).mean(axis=1),
        ]))

    observed, style_only, scrambled = (np.column_stack(v) for v in (observed, style_only, scrambled))
    bag_averages, bag_histograms = (np.column_stack(v) for v in (bag_averages, bag_histograms))
    centered_original, centered_bag, centered_shuffle = (
        np.column_stack(v) for v in (centered_original, centered_bag, centered_shuffle)
    )
    bootstrap = np.random.default_rng(42).integers(len(u), size=(BOOTSTRAP_DRAWS, len(u)))
    raw_loss, corrected_loss = np.mean(residual_losses, axis=0).T
    pair_gains = ((raw_loss - corrected_loss)[u] + (raw_loss - corrected_loss)[v]) / 2
    correction = np.column_stack(correction)
    return {
        "fit_people": len(train),
        "dev_people": len(dev),
        "pairs": len(u),
        "locked_outcomes_evaluated": False,
        "view_A": "Extraversion and Agreeableness, 17 items",
        "view_B": "Neuroticism and Openness, 18 items",
        "target": ("Conscientiousness, 9 items with the published scoring direction" if target is None
                   else "Wave 4 pricing, 40 binary answers. Neither Wave 3 nor Wave 4 enters person histories."),
        "matching": "Hungarian assignment between two fixed halves by average histogram total-variation over both observed views; no target data.",
        "median_matching_distance": float(np.median(distances[i, j])),
        "estimand": "Mean over target items of (forecast_u - forecast_v)*(score_u - score_v), then over matched pairs and views.",
        "scramble": "Within each respondent/domain/key stratum, shuffle responses over question IDs, preserving the exact histogram of each stratum. Refit and average predictions across 32 independent train/dev perturbations.",
        "raw_item_response_ridge": summary(observed, bootstrap),
        "histogram_only_ridge": summary(style_only, bootstrap),
        "domain_key_means_ridge": summary(bag_averages, bootstrap),
        "domain_key_histograms_ridge": summary(bag_histograms, bootstrap),
        "domain_key_histogram_preserved_shuffle": summary(scrambled, bootstrap),
        "raw_minus_shuffle": summary(observed - scrambled, bootstrap),
        "raw_minus_domain_key_means": summary(observed - bag_averages, bootstrap),
        "raw_minus_domain_key_histograms": summary(observed - bag_histograms, bootstrap),
        "raw_minus_histogram": summary(observed - style_only, bootstrap),
        "target_person_location_removed_for_scoring": {
            "field": "Within each person, subtract their mean across target items from both forecasts and outcomes for scoring only.",
            "raw": summary(centered_original, bootstrap),
            "raw_minus_domain_key_histograms": summary(centered_original - centered_bag, bootstrap),
            "raw_minus_shuffle": summary(centered_original - centered_shuffle, bootstrap),
        },
        "residual_calibration_ridge_analogue": {
            "weights_fit_by_5fold_training_mse": weights,
            "assignment_margin": summary(correction, bootstrap),
            "assignment_margin_delta_vs_raw": summary(correction - observed, bootstrap),
            "mse_raw": float(raw_loss.mean()),
            "mse_calibrated": float(corrected_loss.mean()),
            "mse_gain_vs_raw_conditional_pair_bootstrap_95_ci": np.quantile(
                pair_gains[bootstrap].mean(axis=1), [.025, .975]
            ).tolist(),
        },
        "foundations": "Interventions preserve observed response counts and key polarity. They do not identify latent personality or eliminate every response style.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--brockbank-archive", type=Path)
    parser.add_argument("--wave4", type=Path)
    args = parser.parse_args()
    twin, ids = load_closed_excluded(args.source)
    report = {
        "scope": "Development pilot using numerical BFI responses only. Models are ridge, no LoRA.",
        "twin": audit(*twin),
    }
    if args.brockbank_archive:
        report["brockbank"] = audit(*load_brockbank(args.brockbank_archive))
        report["brockbank_scale"] = "Scores mapped linearly from 0–100 to 1–5. Histograms use cutpoints 12.5, 37.5, 62.5 and 87.5 on the original scale. No text eligibility filter."
    if args.wave4:
        report["twin_wave4_pricing"] = audit(*twin, target=load_repeat_choices(args.wave4, ids))
        report["wave4_limit"] = "Exploratory cross-format analysis, pools assigned prices. Assignment scores compare choice codes, not a person's demand conditional on price."
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
