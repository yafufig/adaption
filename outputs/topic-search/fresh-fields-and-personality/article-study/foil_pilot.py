"""Explore supervised choice with donor-text control variates on development only."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from view_pilot import (
    DOMAINS, KEY, VIEWS, WORD_BUDGET, build_inputs, fit_and_score,
    load_development_rows, outcome_and_domain_controls, scoring_metadata,
)


DONORS = 3


def donor_features(items):
    excluded = {abs(index) for facet in KEY.values() for index in facet}
    factors = []
    for domain in DOMAINS:
        retained = np.array([i for i in domain if abs(i) not in excluded])
        factors.append(((items[:, abs(retained)-1]-3) * np.sign(retained)).mean(axis=1))
    return np.column_stack(factors)


def match_donors(features, words, initial, costs, anchors):
    grouped = {view: [] for view in VIEWS[1:]}
    selected_count = np.zeros(len(anchors), dtype=int)
    observed_state = np.column_stack((features, [len(t.split()) for t in anchors]))
    standardized = StandardScaler().fit_transform(observed_state)
    lengths = np.array([min(len(word["ideal"]), len(word["ought"])) for word in words])
    for i, current in enumerate(standardized):
        distance = np.square(standardized-current).mean(axis=1)
        distance[(lengths < costs[i])] = np.inf
        distance[i] = np.inf
        neighbours = np.argsort(distance, kind="stable")[:DONORS]
        selected = neighbours[np.isfinite(distance[neighbours])]
        selected_count[i] = len(selected)
        for view in grouped:
            for donor in selected:
                grouped[view].append((i, initial[i] + " " + " ".join(words[donor][view][:costs[i]])))
    return grouped, selected_count


def get_spoof_losses(x_fit, y_fit, d_fit, x_test, y_test, d_test, donors, counts):
    mean_fit = np.empty_like(y_fit)
    mean_test = np.empty_like(y_test)
    for j in range(y_fit.shape[1]):
        base = LinearRegression().fit(d_fit[:, j], y_fit[:, j])
        mean_fit[:, j] = base.predict(d_fit[:, j])
        mean_test[:, j] = base.predict(d_test[:, j])
    scale = y_fit.std(axis=0, ddof=1)
    residual_fit = (y_fit-mean_fit) / scale
    residual_test = (y_test-mean_test) / scale
    scores = []
    for i, view in enumerate(VIEWS[1:], start=1):
        persons, strings = zip(*donors[view], strict=True)
        vector = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000, sublinear_tf=True)
        x_real = vector.fit_transform(x_fit[i])
        model = Ridge(alpha=10).fit(x_real, residual_fit)
        predicted = model.predict(vector.transform(strings))
        observed = residual_test[np.array(persons)]
        losses = np.square(observed-predicted).mean(axis=1)
        sums = np.bincount(persons, weights=losses, minlength=len(counts))
        scores.append(sums/np.maximum(counts, 1))
    return scores[1]-scores[0]


def interval(base, candidate):
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(base), size=(10000, len(base)))
    gain = 100*(1-candidate[indices].mean(axis=1)/base[indices].mean(axis=1))
    return {"mse": float(candidate.mean()), "relative_reduction_percent": float(100*(1-candidate.mean()/base.mean())),
            "conditional_person_bootstrap_95_percent": np.quantile(gain, [0.025, 0.975]).tolist()}


def run(rows, items, train):
    x, cost = build_inputs(rows)
    y, controls = outcome_and_domain_controls(items)
    donor_state = donor_features(items)
    words = [{view: re.findall(r"[^\W_]+(?:['’][^\W_]+)*", r["texts"][view])
              for view in VIEWS} for r in rows]
    all_train = np.flatnonzero(train)
    dev = np.flatnonzero(~train)
    own = np.empty((len(rows), len(VIEWS)))
    foil = np.empty(len(rows))
    counts = np.zeros(len(rows), dtype=int)
    folds = [(all_train[fit], all_train[valid])
             for fit, valid in KFold(5, shuffle=True, random_state=1221).split(all_train)]
    for fit, valid in folds + [(all_train, dev)]:
        own[valid] = fit_and_score(x[:, fit], y[fit], controls[fit], x[:, valid], y[valid], controls[valid])
        donors, counts[valid] = match_donors(donor_state[valid], [words[i] for i in valid],
                                             x[0, valid], cost[valid], x[0, valid])
        foil[valid] = get_spoof_losses(x[:, fit], y[fit], controls[fit], x[:, valid], y[valid],
                                       controls[valid], donors, counts[valid])
    direct = own[:, 2]-own[:, 1]
    features = np.column_stack((donor_state, [len(t.split()) for t in x[0]]))
    h_oof = np.zeros(len(rows))
    for fit, valid in folds + [(all_train, dev)]:
        observed = fit[counts[fit] > 0]
        h_oof[valid] = Ridge(alpha=10).fit(features[observed], foil[observed]).predict(features[valid])
    nuisance = np.where(counts > 0, foil-h_oof, 0)
    var = np.var(nuisance[train], ddof=1)
    covariance = float(np.cov(nuisance[train], direct[train])[0, 1])
    beta = float(np.clip(covariance/var, 0, 1)) if var else 0
    vector = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000, sublinear_tf=True)
    preview_train = vector.fit_transform(x[0, train])
    preview_dev = vector.transform(x[0, ~train])
    route = {}
    policy_losses = {}
    fixed = 1+np.argmin(own[train, 1:].mean(axis=0))
    base = own[dev, fixed]
    for name, strength in {"ordinary": 0.0, "shrinkage": beta, "unit": 1.0}.items():
        target = direct[train]-strength*nuisance[train]
        estimate = Ridge(alpha=10).fit(preview_train, target).predict(preview_dev)
        choice = np.where(estimate >= 0, 1, 2)
        policy_losses[name] = own[dev, choice]
        route[name] = interval(base, policy_losses[name])
    remnant_prediction = Ridge(alpha=10).fit(preview_train, nuisance[train]).predict(preview_dev)
    denom = np.square(nuisance[~train]).mean()
    diagnostics = {
        "nonzero_donor_train_people": int((counts[train] > 0).sum()),
        "full_donor_validation_people": int((counts[~train] == DONORS).sum()),
        "training_utility_variance": float(np.var(direct[train], ddof=1)),
        "corrected_training_utility_variance": float(np.var(direct[train]-beta*nuisance[train], ddof=1)),
        "validation_utility_variance": float(np.var(direct[dev], ddof=1)),
        "corrected_validation_utility_variance": float(np.var(direct[dev]-beta*nuisance[dev], ddof=1)),
        "validation_nuisance_mean": float(nuisance[dev].mean()),
        "nuisance_out_of_fold_covariance_with_utility": covariance,
        "fitted_beta": beta,
        "remaining_nuisance_predictability_dev": float(1-np.square(nuisance[~train]-remnant_prediction).mean()/denom) if denom else None,
    }
    return {"training_people": int(train.sum()), "validation_people": int((~train).sum()),
            "locked_test_evaluated": False, "fixed_view": VIEWS[fixed],
            "fixed_validation_mse": float(base.mean()), "diagnostics": diagnostics, "policies": route,
            "paired_shrinkage_vs_ordinary": interval(policy_losses["ordinary"], policy_losses["shrinkage"]),
            "scoring_key": scoring_metadata()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, items, train = load_development_rows(args.source)
    result = run(rows, items, train)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
