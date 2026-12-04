"""Compare shared and genre-specific text predictors on budget-matched development data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

from brockbank2025_pilot import load_development
from sibling_pilot import (
    CO_PRIMARY_CONFIDENCE, FOLD_SEED, common_anchor_controls,
    precision_for_future_sample, sample_people, scaled_change,
)
from view_pilot import KEY, build_inputs, load_development_rows


WORDS = 30


def twin_views(path, equal_budget=True):
    rows, items, train = load_development_rows(path)
    strings, costs = build_inputs(rows)
    if not equal_budget:
        return strings[1:].T, items, train, strings[0], costs
    views = []
    keep = []
    for i, initial in enumerate(strings[0]):
        initial_words = initial.split()
        if len(initial_words) < WORDS or costs[i] < WORDS:
            continue
        prefix = initial_words[:WORDS]
        alternatives = []
        for full in strings[1:, i]:
            words = full.split()
            assert words[:len(initial_words)] == initial_words
            alternatives.append(" ".join(prefix + words[len(initial_words):len(initial_words) + WORDS]))
        views.append(alternatives)
        keep.append(i)
    return np.asarray(views), items[keep], train[keep], [""] * len(keep), np.zeros(len(keep))


def brockbank_views(path):
    splits = load_development(path)
    views = [[seed + " " + first, seed + " " + second]
             for texts, _ in splits for seed, first, second in texts]
    # Affine unit conversion. Reverse scoring, centering and standardization follow.
    items = 1 + np.vstack([scores for _, scores in splits]) / 25
    train = np.arange(len(items)) < len(splits[0][1])
    return np.asarray(views), items, train, [""] * len(items), np.zeros(len(items))


def signed_groups(alternative):
    result = []
    for facet, ids in KEY.items():
        if alternative:
            def order(item):
                return hashlib.sha256(f"BFI-form-sensitivity-v1/{facet}/{abs(item)}".encode()).digest()
            ids = sorted(ids, key=order)
        result.append((list(ids[::2]), list(ids[1::2])))
    return result


def form_scores(items, groups):
    outcomes = []
    for half in range(2):
        scores = []
        for facet in groups:
            keys = np.asarray(facet[half])
            scores.append(((items[:, abs(keys) - 1] - 3) * np.sign(keys)).mean(axis=1))
        outcomes.append(np.column_stack(scores))
    return np.stack(outcomes)


def fold_loss_tables(views, forms, anchors, fit, evaluate):
    train_forms = forms[:, fit]
    centers = train_forms.mean(axis=1, keepdims=True)
    scales = np.sqrt(train_forms.var(axis=1, ddof=1).mean(axis=0))
    midpoint = ((train_forms - centers) / scales).mean(axis=0)
    eval_outcomes = (forms[:, evaluate] - centers) / scales
    baseline = LinearRegression().fit(anchors[fit], midpoint)
    residual = midpoint - baseline.predict(anchors[fit])
    offset = baseline.predict(anchors[evaluate])
    vocab = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000, sublinear_tf=True)
    vocab.fit(views[fit].ravel())
    train_x = [vocab.transform(column) for column in views[fit].T]
    eval_x = [vocab.transform(column) for column in views[evaluate].T]
    heads = [Ridge(alpha=10).fit(x, residual) for x in train_x]
    shared = Ridge(alpha=10).fit(vstack(train_x), np.tile(residual, (2, 1)),
                                 sample_weight=np.full(2 * len(fit), 0.5))
    result = {}
    for name, models in (("genre_specific", heads), ("shared", [shared, shared])):
        # Dimensions are form, participant, supplied text, predictor used.
        forecasts = np.stack([
            np.stack([offset + model.predict(x) for model in models], axis=1)
            for x in eval_x
        ], axis=1)
        result[name] = np.square(eval_outcomes[:, :, None, None] - forecasts[None]).mean(axis=-1)
    return result


def per_person(losses, fixed):
    winner = losses.argmin(axis=2)
    same = losses.min(axis=2).mean(axis=0)
    cross = np.take_along_axis(losses, winner[::-1, :, None], axis=2).mean(axis=(0, 2))
    return np.stack((losses[:, :, fixed].mean(axis=0), same, cross))


def summarize(per_author, confidence=0.95, include_precision=False):
    fixed, same, cross = per_author
    bootstrap = sample_people(len(fixed))
    result = {name: scaled_change(fixed, diff, bootstrap, confidence)
              for name, diff in (("same_percent", fixed - same), ("cross_percent", fixed - cross),
                                 ("gap_pp", cross - same))}
    if include_precision:
        result["precision_195_people"] = precision_for_future_sample(fixed, cross - same)
    return result


def text_only_selector(initial, fit, dev, train_losses, dev_losses, fixed_action, confidence):
    vocabulary = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000,
                                 sublinear_tf=True)
    train_matrix = vocabulary.fit_transform(initial[fit])
    direct_contrast = (train_losses[:, :, 1] - train_losses[:, :, 0]).mean(axis=0)
    decision = (Ridge(alpha=10).fit(train_matrix, direct_contrast)
                .predict(vocabulary.transform(initial[dev])) < 0).astype(int)
    dev_mean = dev_losses.mean(axis=0)
    fixed = dev_mean[:, fixed_action]
    chosen = dev_mean[np.arange(len(dev)), decision]
    return scaled_change(fixed, fixed - chosen, sample_people(len(dev)), confidence)


def audit(views, items, train, initial, costs, *, equal_budget=True, include_anchors=True):
    fit = np.flatnonzero(train)
    dev = np.flatnonzero(~train)
    anchors = common_anchor_controls(items, initial, costs)
    if equal_budget:
        assert all(len(s.split()) == 2 * WORDS for s in views.ravel())
        anchors = anchors[:, :5]
    if not include_anchors:
        anchors = np.zeros((len(items), 1)) if equal_budget else anchors[:, 5:]
    confidence = 0.95 if equal_budget else CO_PRIMARY_CONFIDENCE
    result = {"train_people": len(fit), "dev_people": len(dev), "confidence": confidence,
              "bfi_anchor_inputs": include_anchors, "partitions": {}}
    for partition, alternative in (("published_order", False), ("hashed_item_order", True)):
        groups = signed_groups(alternative)
        forms = form_scores(items, groups)
        assert all(not set(map(abs, a)).intersection(map(abs, b)) for a, b in groups)
        form_correlation = {
            facet: float(np.corrcoef(forms[0, dev, column], forms[1, dev, column])[0, 1])
            for column, facet in enumerate(KEY)
        }
        held = fold_loss_tables(views, forms, anchors, fit, dev)
        oof = {key: np.empty((2, len(fit), 2)) for key in held}
        for training, validation in KFold(5, shuffle=True, random_state=FOLD_SEED).split(fit):
            fold = fold_loss_tables(views, forms, anchors, fit[training], fit[validation])
            for name, table in fold.items():
                oof[name][:, validation] = np.diagonal(table, axis1=2, axis2=3)
        entries = {}
        for name, table in held.items():
            action = int(oof[name].mean(axis=(0, 1)).argmin())
            actual = per_person(np.diagonal(table, axis1=2, axis2=3), action)
            # Supply identical evidence to both predictors; average both choices of the common text.
            placebo = np.mean([per_person(table[:, :, i], action) for i in range(2)], axis=0)
            if name == "shared":
                assert np.array_equal(placebo[0], placebo[1]) and np.array_equal(placebo[1], placebo[2])
            entries[name] = {"training_fixed_action_index": action,
                             "real": summarize(actual, confidence, include_precision=not equal_budget),
                             "identical_evidence": summarize(placebo, confidence)}
            if not equal_budget and not include_anchors and name == "shared":
                entries[name]["text_only_direct_vs_fixed_percent"] = text_only_selector(
                    initial, fit, dev, oof[name], np.diagonal(table, axis1=2, axis2=3),
                    action, confidence,
                )
        entries["development_form_correlations"] = form_correlation
        result["partitions"][partition] = entries
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("twin_csv", type=Path)
    parser.add_argument("brockbank_zip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    full_twin = twin_views(args.twin_csv, equal_budget=False)
    brockbank = brockbank_views(args.brockbank_zip)
    report = {
        "scope": "Development only. Person outcomes in locked splits are excluded.",
        "budget": "Equal-budget: 30 seed words plus 30 words of either evidence type. Full Twin: cap 40 seed and continuation, matched continuation length within author.",
        "estimand": "Participant-paired gains with a training-OOF fixed action. Intervals are conditional and descriptive. Same-person draws bootstrap the average over the two identical-evidence counterfactuals.",
        "alternative_form_key": dict(zip(KEY.keys(), signed_groups(True), strict=True)),
        "twin": audit(*twin_views(args.twin_csv)),
        "twin_full": audit(*full_twin, equal_budget=False),
        "twin_full_text_only": audit(*full_twin, equal_budget=False, include_anchors=False),
        "brockbank": audit(*brockbank),
        "brockbank_text_only": audit(*brockbank, include_anchors=False),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
