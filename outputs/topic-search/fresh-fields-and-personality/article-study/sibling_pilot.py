"""Check whether view preferences persist across disjoint BFI item sets.

Run with the original Twin wave 1–3 CSV and an output path. The data loader
returns only training and development participants. All predictions used in
training summaries or to teach a selector are out-of-fold by participant.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

from view_pilot import (
    DOMAINS, KEY, VIEWS, WORD_BUDGET, build_inputs, domain_controls, load_development_rows,
    scoring_metadata,
)


FORM_NAMES = ("A", "B")
FOLD_SEED = 1221
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPLICATES = 10_000
RIDGE_ALPHA = 10
ANCHOR_KEYS = ((36,), (-37, 42), (3, 33), (14, -24), (5, 20))
PRIMARY_MODE = "common_anchors_predictor"
CO_PRIMARY_CONFIDENCE = 0.975
FUTURE_PEOPLE = 195
PLANNED_POWER = 0.80
PRACTICAL_GAP_PP = 1.0


def common_anchor_controls(items, actual_text, extra_cost):
    anchor_items = [item for group in ANCHOR_KEYS for item in group]
    form_items = [[item for keys in KEY.values() for item in keys[form::2]] for form in range(2)]
    all_signed_items = anchor_items + form_items[0] + form_items[1]
    assert len(anchor_items) == 9
    assert len(all_signed_items) == 44 and set(map(abs, all_signed_items)) == set(range(1, 45))
    signed_domain_key = {abs(item): item for domain in DOMAINS for item in domain}
    assert all(signed_domain_key[abs(item)] == item for item in all_signed_items)

    anchors = []
    for keys in ANCHOR_KEYS:
        indices = np.abs(keys) - 1
        anchors.append(((items[:, indices] - 3) * np.sign(keys)).mean(axis=1))
    actual_words = np.array([len(row.split()) for row in actual_text])
    return np.column_stack((*anchors, actual_words, extra_cost))


def item_forms(items):
    return np.stack([
        np.column_stack([
            ((items[:, np.abs(keys) - 1] - 3) * np.sign(keys)).mean(axis=1)
            for keys in (np.array(keys[form::2]) for keys in KEY.values())
        ])
        for form in range(len(FORM_NAMES))
    ])


def fit_view_predictions(fit_text, fit_outcomes, fit_domains, eval_text, eval_domains):
    fit_mean = np.empty_like(fit_outcomes)
    eval_mean = np.empty((len(fit_outcomes), len(eval_domains), fit_outcomes.shape[-1]))
    for facet in range(fit_outcomes.shape[-1]):
        predictor = LinearRegression().fit(fit_domains[:, facet], fit_outcomes[:, :, facet].T)
        fit_mean[:, :, facet] = predictor.predict(fit_domains[:, facet]).T
        eval_mean[:, :, facet] = predictor.predict(eval_domains[:, facet]).T

    residuals = fit_outcomes - fit_mean
    train_matrix = residuals.transpose(1, 0, 2).reshape(len(fit_domains), -1)
    predictions = []
    for fit_strings, eval_strings in zip(fit_text, eval_text, strict=True):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=4,
                                     max_features=15_000, sublinear_tf=True)
        features = vectorizer.fit_transform(fit_strings)
        ridge = Ridge(alpha=RIDGE_ALPHA).fit(features, train_matrix)
        adjustment = ridge.predict(vectorizer.transform(eval_strings))
        adjustment = adjustment.reshape(len(eval_domains), len(fit_outcomes), -1).transpose(1, 0, 2)
        predictions.append(eval_mean + adjustment)
    return np.stack(predictions, axis=-1)


def fold_losses(text, forms, domains, anchor_domains, fit, evaluate):
    fit_forms = forms[:, fit]
    means = fit_forms.mean(axis=1, keepdims=True)
    common_scale = np.sqrt(fit_forms.var(axis=1, ddof=1).mean(axis=0))
    standardized_fit = (fit_forms - means) / common_scale
    standardized_eval = (forms[:, evaluate] - means) / common_scale
    common_target = standardized_fit.mean(axis=0, keepdims=True)
    prediction_targets = np.concatenate((common_target, standardized_fit), axis=0)
    trajectories = fit_view_predictions(
        text[:, fit], prediction_targets, domains[fit], text[:, evaluate], domains[evaluate]
    )
    primary = fit_view_predictions(
        text[:, fit], common_target, anchor_domains[fit], text[:, evaluate], anchor_domains[evaluate]
    )
    loss_primary = np.square(standardized_eval[..., None] - primary).mean(axis=2)
    loss_common = np.square(standardized_eval[..., None] - trajectories[:1]).mean(axis=2)
    loss_separate = np.square(standardized_eval[..., None] - trajectories[1:]).mean(axis=2)
    return {PRIMARY_MODE: loss_primary, "common_predictor": loss_common,
            "separate_predictors_sensitivity": loss_separate}


def summarize_point_and_interval(value, replicates, confidence=0.95):
    valid = np.asarray(replicates)[np.isfinite(replicates)]
    tail = (1 - confidence) / 2
    interval = np.quantile(valid, [tail, 1 - tail]).tolist() if len(valid) else None
    return {"estimate": float(value) if np.isfinite(value) else None,
            f"conditional_person_bootstrap_{100 * confidence:g}_interval": interval}


def sample_people(size):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, size, (BOOTSTRAP_REPLICATES, size), dtype=np.int32
    )


def summarize_gap_association(losses):
    first, second = losses[:, :, 2] - losses[:, :, 1]
    indices = sample_people(len(first))
    correlations = []
    for batch in np.array_split(indices, 20):
        centered_first, centered_second = first[batch], second[batch]
        centered_first -= centered_first.mean(axis=1, keepdims=True)
        centered_second -= centered_second.mean(axis=1, keepdims=True)
        norm_product = np.linalg.norm(centered_first, axis=1) * np.linalg.norm(centered_second, axis=1)
        covariance = (centered_first * centered_second).sum(axis=1)
        correlations.extend(np.divide(covariance, norm_product, out=np.full(len(batch), np.nan),
                                      where=norm_product > 0))
    matching = np.sign(first) == np.sign(second)
    return {
        "people": len(first),
        "pearson_r_signed_loss_gaps": summarize_point_and_interval(
            np.corrcoef(first, second)[0, 1], correlations
        ),
        "fraction_same_sign_including_ties": summarize_point_and_interval(
            matching.mean(), matching[indices].mean(axis=1)
        ),
        "zero_gaps": dict(zip(FORM_NAMES, (int((first == 0).sum()), int((second == 0).sum())))),
        "mean_losses_by_form_and_view": {
            form: dict(zip(VIEWS, losses[index].mean(axis=0).tolist()))
            for index, form in enumerate(FORM_NAMES)
        },
    }


def scaled_change(reference, change, indices, confidence=0.95):
    return summarize_point_and_interval(
        100 * change.mean() / reference.mean(),
        100 * change[indices].mean(axis=1) / reference[indices].mean(axis=1),
        confidence,
    )


def development_transfers(train_losses, dev_losses, actual_train, actual_dev, allowed_controls=None):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=4,
                                 max_features=15_000, sublinear_tf=True)
    features_train = vectorizer.fit_transform(actual_train)
    features_dev = vectorizer.transform(actual_dev)
    if allowed_controls is not None:
        control_train, control_dev = allowed_controls
        scaler = StandardScaler().fit(control_train)
        features_train = hstack((features_train, scaler.transform(control_train)), format="csr")
        features_dev = hstack((features_dev, scaler.transform(control_dev)), format="csr")
    gains = (train_losses[:, :, 2] - train_losses[:, :, 1]).T
    adaptive = Ridge(alpha=RIDGE_ALPHA).fit(features_train, gains).predict(features_dev).T
    fixed_choices = 1 + np.argmin(train_losses[:, :, 1:].mean(axis=1), axis=1)
    indices = sample_people(len(actual_dev))
    person = np.arange(len(actual_dev))
    result = {}
    for source, source_name in enumerate(FORM_NAMES):
        learned_choice = np.where(adaptive[source] >= 0, 1, 2)
        anchor_choice = 1 + np.argmin(dev_losses[source, :, 1:], axis=1)
        source_fixed = fixed_choices[source]
        for target, target_name in enumerate(FORM_NAMES):
            losses = dev_losses[target]
            target_fixed = fixed_choices[target]
            actions = {
                "learned_selector": losses[person, learned_choice],
                "retrospective_selector_on_source_outcome": losses[person, anchor_choice],
                "retrospective_selector_on_scoring_outcome": losses[:, 1:].min(axis=1),
            }
            scoring_oracle_regret = (actions["retrospective_selector_on_source_outcome"]
                                     - actions["retrospective_selector_on_scoring_outcome"])
            result[f"{source_name}_to_{target_name}"] = {
                "source_training_fixed_action": VIEWS[source_fixed],
                "scoring_training_fixed_action": VIEWS[target_fixed],
                "learned_ideal_choices": int((learned_choice == 1).sum()),
                "retrospective_source_ideal_choices": int((anchor_choice == 1).sum()),
                "relative_mse_gain_percent_vs_source_fixed": {
                    name: scaled_change(losses[:, source_fixed], losses[:, source_fixed] - loss, indices)
                    for name, loss in actions.items()
                },
                "relative_mse_gain_percent_vs_scoring_fixed": {
                    name: scaled_change(losses[:, target_fixed], losses[:, target_fixed] - loss, indices)
                    for name, loss in actions.items()
                },
                "retrospective_transfer_regret_percentage_points_of_scoring_fixed_mse": scaled_change(
                    losses[:, target_fixed], scoring_oracle_regret, indices
                ),
            }
    return result


def precision_for_future_sample(reference, change):
    ratio = change.mean() / reference.mean()
    influence_pp = 100 * (change - ratio * reference) / reference.mean()
    influence_sd = influence_pp.std(ddof=1)
    standard_error = influence_sd / np.sqrt(FUTURE_PEOPLE)
    standard_normal = NormalDist()
    critical = standard_normal.inv_cdf((1 + CO_PRIMARY_CONFIDENCE) / 2)
    margin = (critical + standard_normal.inv_cdf(PLANNED_POWER)) * standard_error
    observed_gap = 100 * ratio
    power_at_observed = standard_normal.cdf((observed_gap - PRACTICAL_GAP_PP) / standard_error - critical)
    return {
        "development_people": len(reference),
        "future_people": FUTURE_PEOPLE,
        "two_sided_interval_level": CO_PRIMARY_CONFIDENCE,
        "power": PLANNED_POWER,
        "practical_threshold_pp": PRACTICAL_GAP_PP,
        "paired_linearized_influence_sd_pp": float(influence_sd),
        "future_standard_error_pp": float(standard_error),
        "mde_above_threshold_pp": float(margin),
        "minimum_true_gap_for_planned_power_pp": float(PRACTICAL_GAP_PP + margin),
        "approximate_power_at_development_estimate": power_at_observed,
        "scope": "Normal approximation conditional on fitted scorer and frozen ideal-or-ought comparator. The delta-method influence for 100*mean(change)/mean(reference) is 100*(change - fitted_ratio*reference)/mean(reference).",
    }


def symmetric_retrospective_comparison(train_losses, dev_losses, confidence=0.95):
    pooled_fixed_choice = 1 + np.argmin(train_losses[:, :, 1:].mean(axis=(0, 1)))
    fixed = dev_losses[:, :, pooled_fixed_choice].mean(axis=0)
    ideal_or_ought = dev_losses[:, :, 1:]
    chosen_on_each_form = np.argmin(ideal_or_ought, axis=2)
    same = ideal_or_ought.min(axis=2).mean(axis=0)
    chosen_on_other_form = chosen_on_each_form[::-1, :, None]
    cross = np.take_along_axis(ideal_or_ought, chosen_on_other_form, axis=2).mean(axis=(0, 2))
    mismatch = chosen_on_each_form[0] != chosen_on_each_form[1]
    gaps = ideal_or_ought[:, :, 1] - ideal_or_ought[:, :, 0]
    assert np.allclose(cross - same, mismatch * np.abs(gaps).mean(axis=0))
    indices = sample_people(len(fixed))
    result = {
        "pooled_training_fixed_action": VIEWS[pooled_fixed_choice],
        "relative_mse_gain_percent_same_form": scaled_change(fixed, fixed - same, indices, confidence),
        "relative_mse_gain_percent_cross_form": scaled_change(fixed, fixed - cross, indices, confidence),
        "same_minus_cross_percentage_points": scaled_change(fixed, cross - same, indices, confidence),
    }
    if confidence == CO_PRIMARY_CONFIDENCE:
        result["people_with_different_actions"] = int(mismatch.sum())
        result["mean_pooled_fixed_mse"] = float(fixed.mean())
        result["mean_paired_cross_minus_same_mse"] = float((cross - same).mean())
        result["precision_from_development_pairs"] = precision_for_future_sample(fixed, cross - same)
    return result


def synthetic_flip_example():
    forecasts = np.array([0.4, -0.2])
    form_outcomes = np.array([0.6, -0.4])
    squared_errors = np.square(form_outcomes[:, None] - forecasts)
    chosen = squared_errors.argmin(axis=1)
    same = squared_errors.min(axis=1).mean()
    cross = squared_errors[np.arange(len(FORM_NAMES)), chosen[::-1]].mean()
    return {
        "scope": "Constructed single-facet example. Contains no participant responses or predictions.",
        "shared_forecasts_ideal_then_ought": forecasts.tolist(),
        "standardized_form_outcomes_A_then_B": form_outcomes.tolist(),
        "squared_errors_ideal_then_ought_by_form": squared_errors.round(2).tolist(),
        "chosen_view_by_form": [VIEWS[view + 1] for view in chosen],
        "same_form_mean_squared_error": round(float(same), 2),
        "cross_form_mean_squared_error": round(float(cross), 2),
        "cross_minus_same": round(float(cross - same), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, items, is_train = load_development_rows(args.source)
    assert {row["split"] for row in rows} == {"train", "validation"}
    text, costs = build_inputs(rows)
    forms = item_forms(items)
    domains = domain_controls(items)
    anchors = common_anchor_controls(items, text[0], costs)
    anchor_domains = np.broadcast_to(anchors[:, None, :], (len(rows), len(KEY), anchors.shape[1]))
    train, dev = np.flatnonzero(is_train), np.flatnonzero(~is_train)
    holdout = fold_losses(text, forms, domains, anchor_domains, train, dev)
    oof = {key: np.empty((len(FORM_NAMES), len(train), len(VIEWS))) for key in holdout}
    for fit, evaluate in KFold(5, shuffle=True, random_state=FOLD_SEED).split(train):
        folds = fold_losses(text, forms, domains, anchor_domains, train[fit], train[evaluate])
        for key, losses in folds.items():
            oof[key][:, evaluate] = losses
    with args.source.open("rb") as source:
        source_hash = hashlib.file_digest(source, "sha256").hexdigest()

    result = {
        "scope": "Exploratory development pilot. No locked test outcomes or predictions used.",
        "source_sha256": source_hash,
        "training_people": len(train),
        "development_people": len(dev),
        "test_evaluated": False,
        "candidate_word_cap": WORD_BUDGET,
        "development_median_extra_words": float(np.median(costs[dev])),
        "scoring_key": scoring_metadata(),
        "primary_experiment": PRIMARY_MODE,
        "common_anchor_items_signed": [list(keys) for keys in ANCHOR_KEYS],
        "synthetic_flip_example": synthetic_flip_example(),
        "form_items_signed": {
            facet: dict(zip(FORM_NAMES, (list(keys[::2]), list(keys[1::2]))))
            for facet, keys in KEY.items()
        },
        "scoring": {
            "raw_form": "Y_r = mean_j(sign_j * (item_j - 3)), using only the signed items of form r.",
            "standardization": "Z_r = (Y_r - train_mean(Y_r)) / sqrt((train_var(Y_A) + train_var(Y_B)) / 2), per facet. Variances use ddof=1. Each fitting fold uses its own training rows.",
            "common_predictor": "One prediction per person, view and facet from an equal-weight (Z_A+Z_B)/2 training target, evaluated against both forms.",
            "common_anchors_predictor": "The main common predictor and exploratory selector receive only the text available at that stage, the nine signed BFI items outside all ten scored facets averaged into five predictors, the actual words shown, and the shared capped extra word cost. Separate untruncated candidate lengths are excluded.",
            "separate_predictors_sensitivity": "Same training-only scaling and feature pipeline, with one predictor per form.",
            "broad_controls": "Both sensitivity modes exclude all items in the corresponding facet from both forms' broad domain controls. All outcomes omit participant acquiescence adjustment.",
            "signed_gap": "L(ought) - L(ideal); L is mean squared error over the ten standardized facets.",
            "ties": "Treat exact zero as a distinct sign in association and choose ideal for decision ties.",
            "bootstrap": "Percentile bootstrap over paired participants conditional on fitted scorers and policies. OOF intervals are descriptive and omit dependence from training across folds.",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "fold_seed": FOLD_SEED,
        },
        "experiments": {
            key: {
                "training_oof": summarize_gap_association(oof[key]),
                "development": summarize_gap_association(losses),
                "development_transfers": development_transfers(
                    oof[key], losses, text[0, train], text[0, dev],
                    allowed_controls=(anchors[train], anchors[dev]) if key == PRIMARY_MODE else None,
                ),
                "development_symmetric_retrospective": symmetric_retrospective_comparison(
                    oof[key], losses, CO_PRIMARY_CONFIDENCE if key == PRIMARY_MODE else 0.95,
                ),
            }
            for key, losses in holdout.items()
        },
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
