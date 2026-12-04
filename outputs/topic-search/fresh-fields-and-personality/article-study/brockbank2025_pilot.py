"""Run the Brockbank 2025 same/donor-text probe on development people only."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from brockbank2025_audit import (
    ANSWERS, BUDGET, COMMIT, SCORES, group_rows, ordered_word_groups,
    participant_splits, read_csv, read_pinned_archive, require,
)
from sibling_pilot import FOLD_SEED, sample_people, scaled_change
from view_pilot import DOMAINS, KEY


DONORS = 3


def load_development(archive):
    files = read_pinned_archive(archive, (ANSWERS, SCORES))
    by_person = group_rows(read_csv(files[ANSWERS]))
    partitions = participant_splits(by_person)
    selected = {}
    for split in ("development_fit", "development_validate"):
        eligible = {}
        for person in partitions[split]:
            seed_personal, seed_small_talk, personal, small_talk = ordered_word_groups(person, by_person[person])
            seed = seed_personal + seed_small_talk
            if min(len(seed), len(personal), len(small_talk)) >= BUDGET:
                eligible[person] = tuple(" ".join(view[:BUDGET]) for view in (seed, personal, small_talk))
        selected[split] = eligible

    visible_people = set().union(*(group.keys() for group in selected.values()))
    values = {person: {} for person in visible_people}
    for row in read_csv(files[SCORES]):
        person = row["subjectID"]
        if person in visible_people and row["scaleCategory"] == "personality":
            item = int(row["scaleID"]) - 19
            values[person][item] = float(row["response"])

    splits = []
    for visible in selected.values():
        words = list(visible.values())
        items = np.array([[values[person][i] for i in range(1, 45)] for person in visible])
        splits.append((words, items))
    require([len(words) for words, _ in splits] == [96, 35], "Unexpected eligible development counts")
    return splits


def scores(items, groups):
    centered = items - 50.0
    result = []
    for group in groups:
        indices = np.asarray(group, dtype=int)
        result.append((centered[:, np.abs(indices) - 1] * np.sign(indices)).mean(axis=1))
    return np.column_stack(result)


def domain_features(items, excluded):
    groups = [[i for i in domain if abs(i) not in excluded] for domain in DOMAINS]
    return scores(items, groups)


def item_forms(items):
    return np.stack([scores(items, [keys[form::2] for keys in KEY.values()]) for form in range(2)])


def targets_and_means(items_fit, items_eval):
    facets = list(KEY.values())
    form_fit = item_forms(items_fit)
    means = form_fit.mean(axis=1, keepdims=True)
    common_scale = np.sqrt(form_fit.var(axis=1, ddof=1).mean(axis=0))
    fit_midpoint = ((form_fit - means) / common_scale).mean(axis=0)
    eval_forms = (item_forms(items_eval) - means) / common_scale
    fit_means = np.empty_like(fit_midpoint)
    eval_means = np.empty_like(eval_forms[0])
    for column, facet in enumerate(facets):
        excluded = set(map(abs, facet))
        fit_domain = domain_features(items_fit, excluded)
        eval_domain = domain_features(items_eval, excluded)
        model = LinearRegression().fit(fit_domain, fit_midpoint[:, column])
        fit_means[:, column] = model.predict(fit_domain)
        eval_means[:, column] = model.predict(eval_domain)
    return fit_midpoint - fit_means, eval_forms - eval_means


def read_conditions(texts):
    return [text for seed, personal, small_talk in texts
            for text in (seed, seed + " " + personal, seed + " " + small_talk)]


def donor_indices(items_fit, items_dev):
    excluded = {abs(index) for facet in KEY.values() for index in facet}
    fit = domain_features(items_fit, excluded)
    scale = StandardScaler().fit(fit)
    fit_features = scale.transform(fit)
    dev_features = scale.transform(domain_features(items_dev, excluded))
    distances = np.square(dev_features[:, None] - fit_features[None, :]).sum(axis=2)
    return np.argsort(distances, axis=1, kind="stable")[:, :DONORS]


def summarize(seed, own, foil):
    own_contrast = own[:, 1] - own[:, 0]
    foil_contrast = foil[:, 1] - foil[:, 0]
    contrast = own_contrast - foil_contrast
    bootstrap = np.random.default_rng(42).integers(0, len(seed), size=(10000, len(seed)))
    return {
        "development_mean_scaled_mse": {
            "seed_only": float(seed.mean()),
            "own_personal": float(own[:, 0].mean()),
            "own_small_talk": float(own[:, 1].mean()),
            "matched_donor_personal": float(foil[:, 0].mean()),
            "matched_donor_small_talk": float(foil[:, 1].mean()),
            "own_post_hoc_oracle": float(own.min(axis=1).mean()),
        },
        "contrast_sign": "MSE(small talk) minus MSE(personal); positive favors personal",
        "same_author_contrast_mean": float(own_contrast.mean()),
        "cross_author_contrast_mean": float(foil_contrast.mean()),
        "same_minus_cross_contrast_mean": float(contrast.mean()),
        "same_minus_cross_conditional_recipient_bootstrap_95_percent": np.quantile(
            contrast[bootstrap].mean(axis=1), [.025, .975]).tolist(),
        "same_author_winners": {
            "personal": int((own_contrast > 0).sum()),
            "small_talk": int((own_contrast < 0).sum()),
            "tie": int((own_contrast == 0).sum()),
        },
    }


def predict_losses(text_fit, items_fit, text_eval, items_eval, foil_text=None):
    y_fit, eval_forms = targets_and_means(items_fit, items_eval)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    features = vectorizer.fit_transform(read_conditions(text_fit))
    predictor = Ridge(alpha=10).fit(features, np.repeat(y_fit, 3, axis=0))
    own_pred = predictor.predict(vectorizer.transform(read_conditions(text_eval))).reshape(len(items_eval), 3, -1)
    own_losses = np.square(own_pred[None] - eval_forms[:, :, None]).mean(axis=3)
    if foil_text is None:
        return own_losses, None
    foil_pred = predictor.predict(vectorizer.transform(foil_text)).reshape(len(items_eval), DONORS, 2, -1)
    foil_losses = np.square(foil_pred[None] - eval_forms[:, :, None, None]).mean(axis=(2, 4))
    return own_losses, foil_losses


def form_comparison(train_losses, dev_losses):
    names = ("personal", "small_talk")
    fixed_choice = int(np.argmin(train_losses[:, :, 1:].mean(axis=(0, 1))))
    candidates = dev_losses[:, :, 1:]
    selected = candidates.argmin(axis=2)
    fixed = candidates[:, :, fixed_choice].mean(axis=0)
    same = candidates.min(axis=2).mean(axis=0)
    cross = np.take_along_axis(candidates, selected[::-1, :, None], axis=2).mean(axis=(0, 2))
    signed = candidates[:, :, 1] - candidates[:, :, 0]
    identity = np.abs(signed).mean(axis=0) * (selected[0] != selected[1])
    require(np.allclose(cross - same, identity), "Symmetric cross-form gap failed its algebraic check")
    bootstrap = sample_people(len(fixed))
    return {
        "form_key": "Alternating positions of published signed items in each facet, as in sibling_pilot.py.",
        "fixed_action_selected_by_training_oof": names[fixed_choice],
        "fixed_mean_scaled_mse": float(fixed.mean()),
        "relative_mse_gain_percent_same_form": scaled_change(fixed, fixed - same, bootstrap),
        "relative_mse_gain_percent_cross_form": scaled_change(fixed, fixed - cross, bootstrap),
        "same_minus_cross_percentage_points": scaled_change(fixed, cross - same, bootstrap),
        "people_whose_best_action_differs_between_forms": int((selected[0] != selected[1]).sum()),
    }


def run(archive):
    (text_fit, items_fit), (text_dev, items_dev) = load_development(archive)
    matched = donor_indices(items_fit, items_dev)
    paired_foils = [seed + " " + text_fit[donor][action]
                   for (seed, _, _), donors in zip(text_dev, matched, strict=True)
                   for donor in donors for action in (1, 2)]
    own_by_form, foil_by_form = predict_losses(text_fit, items_fit, text_dev, items_dev, paired_foils)
    oof = np.empty((2, len(items_fit), 3))
    for fit, evaluate in KFold(5, shuffle=True, random_state=FOLD_SEED).split(items_fit):
        oof[:, evaluate], _ = predict_losses(
            [text_fit[i] for i in fit], items_fit[fit], [text_fit[i] for i in evaluate], items_fit[evaluate]
        )
    own = own_by_form.mean(axis=0)
    foil = foil_by_form.mean(axis=0)
    return {
        "archive_commit": COMMIT,
        "training_people": len(items_fit),
        "validation_people": len(items_dev),
        "locked_test_evaluated": False,
        "word_budget_per_view": BUDGET,
        "matched_donors_per_validation_person": DONORS,
        "donor_pool": "96 eligible training authors; nearest neighbors using disjoint domain anchors and training-only normalization.",
        "predictor": "One pooled TF-IDF ridge across seed and both own continuations; fit the midpoint of the two centered item forms with pooled training variances, then score the same prediction against both forms.",
        "scope": "Developmental contrasts; fixed fitted predictor, fixed policy and donor assignments in bootstrap. No adapted policy or unseen test was evaluated.",
        "same_vs_cross_author": summarize(own[:, 0], own[:, 1:], foil),
        "same_vs_cross_item_form": form_comparison(oof, own_by_form),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
