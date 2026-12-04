"""Audit value of selecting a second human-written view. Test writers are excluded."""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data-expansion"))
from prepare import ACQUIESCENCE, KEY, split


VIEWS = ("actual", "ideal", "ought")
WORD_BUDGET = 40
SOURCE_TEXT_COLUMNS = {"actual": "QID270_TEXT", "ideal": "QID268_TEXT", "ought": "QID269_TEXT"}

# The article study uses 31R for Extraversion. The historical endorsement
# results used +31 in their domain control, and keep their original code.
DOMAINS = (
    (1, -6, 11, 16, -21, 26, -31, 36),
    (-2, 7, -12, 17, 22, -27, 32, -37, 42),
    (3, -8, 13, -18, -23, 28, 33, 38, -43),
    (4, -9, 14, 19, -24, 29, -34, 39),
    (5, 10, 15, 20, 25, 30, -35, 40, -41, 44),
)


def scoring_metadata():
    return {
        "bfi44_extraversion_items_signed": list(DOMAINS[0]),
        "bfi44_assertiveness_items_signed": list(KEY["assertiveness"]),
    }


def load_development_rows(source):
    rows, responses = [], []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            participant = hashlib.sha256(("Twin-2K-500:" + raw["pid"]).encode()).hexdigest()[:20]
            part = split(participant)
            if part not in {"train", "validation"}:
                continue
            texts = {name: raw[column].strip() for name, column in SOURCE_TEXT_COLUMNS.items()}
            rows.append({"participant_group": participant, "split": part, "texts": texts})
            responses.append([int(raw[f"QID25_{index}"]) for index in range(1, 45)])
    train = np.array([row["split"] == "train" for row in rows])
    items = np.asarray(responses)
    assert (train.sum(), (~train).sum()) == (1655, 208)
    assert len({row["participant_group"] for row in rows}) == len(rows)
    assert ((1 <= items) & (items <= 5)).all()
    return rows, items, train


def build_inputs(rows):
    observed = [[], [], []]
    costs = []
    for row in rows:
        words = {view: re.findall(r"[^\W_]+(?:['’][^\W_]+)*", row["texts"][view])
                 for view in VIEWS}
        extra_budget = min(WORD_BUDGET, len(words["ideal"]), len(words["ought"]))
        initial = " ".join(words["actual"][:WORD_BUDGET])
        observed[0].append(initial)
        for extra, view in enumerate(VIEWS[1:], start=1):
            observed[extra].append(initial + " " + " ".join(words[view][:extra_budget]))
        costs.append(extra_budget)
    return np.array(observed, dtype=object), np.array(costs)


def domain_controls(items):
    controls = []
    for facet in KEY.values():
        excluded = set(map(abs, facet))
        factors = []
        for domain in DOMAINS:
            kept = np.array([i for i in domain if abs(i) not in excluded])
            factors.append(((items[:, abs(kept)-1]-3) * np.sign(kept)).mean(axis=1))
        controls.append(np.column_stack(factors))
    return np.stack(controls, axis=1)


def outcome_and_domain_controls(items):
    respondent_center = items[:, np.asarray(ACQUIESCENCE)-1].mean(axis=1, keepdims=True)
    centered = items - respondent_center
    facets = []
    for signed_items in KEY.values():
        indices = np.abs(signed_items) - 1
        facets.append((centered[:, indices] * np.sign(signed_items)).mean(axis=1))
    outcomes = np.round(np.column_stack(facets), decimals=5)
    return outcomes, domain_controls(items)


def fit_and_score(x_fit, y_fit, d_fit, x_test, y_test, d_test):
    expected_fit = np.empty_like(y_fit)
    expected_test = np.empty_like(y_test)
    for facet in range(y_fit.shape[1]):
        base = LinearRegression().fit(d_fit[:, facet], y_fit[:, facet])
        expected_fit[:, facet] = base.predict(d_fit[:, facet])
        expected_test[:, facet] = base.predict(d_test[:, facet])
    scales = y_fit.std(axis=0, ddof=1)
    train_residual = (y_fit-expected_fit) / scales
    test_residual = (y_test-expected_test) / scales
    losses = []
    for fit_strings, test_strings in zip(x_fit, x_test, strict=True):
        vector = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000, sublinear_tf=True)
        features_fit = vector.fit_transform(fit_strings)
        features_test = vector.transform(test_strings)
        residual = Ridge(alpha=10).fit(features_fit, train_residual).predict(features_test)
        losses.append(np.square(test_residual-residual).mean(axis=1))
    return np.column_stack(losses)


def summarize_policy(training_losses, validation_losses, x_train, x_validation, costs):
    fit_view = 1 + np.argmin(training_losses[:, 1:].mean(axis=0))
    vector = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000, sublinear_tf=True)
    policy_features = vector.fit_transform(x_train[0])
    # Positive labels mean that revealing ideal had lower out-of-fold error.
    improvement = training_losses[:, 2]-training_losses[:, 1]
    policy = Ridge(alpha=10).fit(policy_features, improvement)
    decision = np.where(policy.predict(vector.transform(x_validation[0])) >= 0, 1, 2)
    pos = np.arange(len(validation_losses))
    loss_adaptive = validation_losses[pos, decision]
    loss_fixed = validation_losses[:, fit_view]
    random_expected = validation_losses[:, 1:].mean(axis=1)
    oracle = validation_losses[:, 1:].min(axis=1)
    average_gap = (loss_fixed-oracle).mean()
    rng = np.random.default_rng(42)
    resamples = rng.integers(0, len(loss_fixed), size=(10000, len(loss_fixed)))
    gains = 100 * (1-loss_adaptive[resamples].mean(axis=1)/loss_fixed[resamples].mean(axis=1))
    oracle_gains = 100 * (1-oracle[resamples].mean(axis=1)/loss_fixed[resamples].mean(axis=1))
    paired_sd = float((loss_fixed-loss_adaptive).std(ddof=1))
    return {
        "validation_people": len(validation_losses),
        "median_extra_word_cost": float(np.median(costs)),
        "zero_word_opportunities": int((costs == 0).sum()),
        "fitted_fixed_policy": VIEWS[fit_view],
        "oof_train_loss": dict(zip(VIEWS, training_losses.mean(axis=0).tolist())),
        "validation":{
            "actual_only": float(validation_losses[:, 0].mean()),
            "actual_plus_ideal": float(validation_losses[:, 1].mean()),
            "actual_plus_ought": float(validation_losses[:, 2].mean()),
            "random_plus_one_expected_loss": float(random_expected.mean()),
            "fixed_plus_one_loss": float(loss_fixed.mean()),
            "lexical_policy_plus_one_loss": float(loss_adaptive.mean()),
            "oracle_plus_one_loss": float(oracle.mean()),
        },
        "adaptive_relative_mse_reduction_percent": float(100*(1-loss_adaptive.mean()/loss_fixed.mean())),
        "adaptive_conditional_bootstrap_95_interval_percent": np.quantile(gains, [0.025, 0.975]).tolist(),
        "oracle_relative_mse_reduction_percent": float(100*average_gap/loss_fixed.mean()),
        "oracle_conditional_bootstrap_95_interval_percent": np.quantile(oracle_gains, [0.025, 0.975]).tolist(),
        "pilot_paired_loss_difference_sd": paired_sd,
        "illustrative_relative_mde_percent_at_195_people": float(100*2.8*paired_sd/np.sqrt(195)/loss_fixed.mean()),
        "ideal_oracle_wins": int((validation_losses[:, 1] < validation_losses[:, 2]).sum()),
        "ought_oracle_wins": int((validation_losses[:, 2] < validation_losses[:, 1]).sum()),
        "lexical_policy_picks_ideal": int((decision == 1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, items, train = load_development_rows(args.source)
    annotated, costs = build_inputs(rows)
    outcomes, controls = outcome_and_domain_controls(items)
    x_train, y_train, d_train = annotated[:, train], outcomes[train], controls[train]
    x_validation, y_validation, d_validation = annotated[:, ~train], outcomes[~train], controls[~train]
    training_losses = np.empty((len(x_train[0]), len(VIEWS)))
    for fit, valid in KFold(5, shuffle=True, random_state=1221).split(y_train):
        training_losses[valid] = fit_and_score(x_train[:, fit], y_train[fit], d_train[fit],
                                              x_train[:, valid], y_train[valid], d_train[valid])
    validation_losses = fit_and_score(x_train, y_train, d_train, x_validation, y_validation, d_validation)
    result = summarize_policy(training_losses, validation_losses, x_train, x_validation, costs[~train])
    result.update(training_people=len(y_train), candidate_word_cap=WORD_BUDGET, test_evaluated=False)
    result["scoring_key"] = scoring_metadata()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
