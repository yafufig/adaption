"""Development-only nested control-variate experiment for Twin-2K-500."""
import argparse
from functools import cache
import hashlib
import itertools
import json
from pathlib import Path
import re
from statistics import NormalDist

import numpy as np
from scipy.sparse import hstack, vstack
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from sibling_pilot import FOLD_SEED, common_anchor_controls, item_forms, sample_people
from view_pilot import VIEWS, build_inputs, load_development_rows

ALL = frozenset(range(5))
DEV = 5
N_DONORS = 3
KINDS = ("matched", "random", "far")
STATE = ("E", "A", "C", "N", "O", "seed_words", "extra_budget")
GRID = list(itertools.product((8, 32), (1., 10., 100.)))
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def lexical():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15_000, sublinear_tf=True)


def embed(text, directory):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(text), 32):
            tokens = tokenizer(list(text[start:start + 32]), padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
            hidden = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            result.append(torch.nn.functional.normalize(pooled, p=2, dim=1).numpy())
    return np.concatenate(result).astype(np.float64)


def signed_gap(own):
    return own[:, 2] - own[:, 1]


class NestedStudy:
    def __init__(self, source, model_directory):
        self.rows, items, train = load_development_rows(source)
        self.text, self.cost = build_inputs(self.rows)
        self.forms = item_forms(items)
        self.state = common_anchor_controls(items, self.text[0], self.cost)
        self.words = [{key: re.findall(r"[^\W_]+(?:['’][^\W_]+)*", row["texts"][key])
                       for key in VIEWS[1:]} for row in self.rows]
        self.embedding = embed(self.text[0], model_directory)
        training = np.flatnonzero(train)
        self.ids = {j: training[valid] for j, (_, valid) in enumerate(
            KFold(5, shuffle=True, random_state=FOLD_SEED).split(training))}
        self.ids[DEV] = np.flatnonzero(~train)
        self.raw_count = 0

    @cache
    def pool_ids(self, pool):
        return np.sort(np.concatenate([self.ids[c] for c in sorted(pool)]))

    def combine(self, pool, arrays):
        concatenated = np.concatenate([self.ids[c] for c in sorted(pool)])
        return np.concatenate(arrays)[np.argsort(concatenated)]

    @cache
    def scorer(self, pool):
        idx = self.pool_ids(pool)
        forms = self.forms[:, idx]
        center = forms.mean(axis=1, keepdims=True)
        scale = np.sqrt(forms.var(axis=1, ddof=1).mean(axis=0))
        mid = ((forms - center) / scale).mean(axis=0)
        baseline = LinearRegression().fit(self.state[idx], mid)
        resid = mid - baseline.predict(self.state[idx])
        # Exact shared scorer from scorer_sensitivity.fold_loss_tables.
        views = self.text[1:, idx].T
        vocab = lexical().fit(views.ravel())
        matrix = vstack([vocab.transform(column) for column in views.T])
        head = Ridge(alpha=10).fit(matrix, np.tile(resid, (2, 1)),
                                   sample_weight=np.full(2 * len(idx), 0.5))
        return center, scale, baseline, vocab, head

    def choose_donors(self, fit, target):
        assert not np.intersect1d(fit, target).size
        scaler = StandardScaler().fit(self.state[fit])
        fit_state = scaler.transform(self.state[fit])
        target_state = scaler.transform(self.state[target])
        groups = np.full((len(target), len(KINDS), N_DONORS), -1, dtype=int)
        balance = np.full((len(target), len(KINDS), self.state.shape[1]), np.nan)
        distances = np.full((len(target), len(KINDS)), np.nan)
        for pos, who in enumerate(target):
            candidates = np.flatnonzero(self.cost[fit] >= self.cost[who])
            if len(candidates) < N_DONORS:
                continue
            delta = fit_state[candidates] - target_state[pos]
            dist = np.sqrt(np.square(delta).mean(axis=1))
            ranks = np.argsort(dist, kind="stable")
            # Conditional on the author's length requirement; no labels select any donor.
            seed = int(self.rows[who]["participant_group"][:12], 16)
            random = np.random.default_rng([FOLD_SEED, seed]).choice(len(ranks), N_DONORS, replace=False)
            for k, nearest in enumerate((ranks[:N_DONORS], random, ranks[-N_DONORS:])):
                groups[pos, k] = fit[candidates[nearest]]
                balance[pos, k] = np.abs(delta[nearest]).mean(axis=0)
                distances[pos, k] = dist[nearest].mean()
        return groups, distances, balance

    @cache
    def raw(self, pool, dest):
        assert dest not in pool and DEV not in pool
        fit, target = self.pool_ids(pool), self.ids[dest]
        center, scale, base, vocab, head = self.scorer(pool)
        truth = (self.forms[:, target] - center) / scale
        offset = base.predict(self.state[target])
        def loss(strings, recipients):
            forecasts = offset[recipients] + head.predict(vocab.transform(strings))
            return np.square(truth[:, recipients] - forecasts).mean(axis=(0, 2))
        positions = np.arange(len(target))
        own = np.column_stack([loss(t[target], positions) for t in self.text])
        groups, distances, balance = self.choose_donors(fit, target)
        valid = np.flatnonzero(groups[:, 0, 0] >= 0)
        donors = groups[valid].ravel()
        recipients = np.repeat(valid, len(KINDS) * N_DONORS)
        foil = np.full((len(target), len(KINDS)), np.nan)
        if len(valid):
            donor_losses = []
            for view in VIEWS[1:]:
                strings = [self.text[0, target[p]] + " " + " ".join(self.words[d][view][:self.cost[target[p]]])
                           for p, d in zip(recipients, donors, strict=True)]
                donor_losses.append(loss(strings, recipients))
            foil[valid] = (donor_losses[1] - donor_losses[0]).reshape(len(valid), len(KINDS), N_DONORS).mean(axis=2)
        self.raw_count += 1
        return own, foil, distances, balance

    @cache
    def oof(self, pool):
        blocks = [self.raw(pool - {c}, c) for c in sorted(pool)]
        return tuple(self.combine(pool, [block[i] for block in blocks]) for i in range(2))

    @cache
    def design(self, pool, dest):
        fit, target = self.pool_ids(pool), self.ids[dest]
        scaler = StandardScaler().fit(self.state[fit])
        # PCA, scales, and coefficients are fitted on this pool only.
        pca = PCA(n_components=32, svd_solver="randomized", random_state=931).fit(self.embedding[fit])
        return (scaler.transform(self.state[fit]), scaler.transform(self.state[target]),
                pca.transform(self.embedding[fit]), pca.transform(self.embedding[target]))

    @cache
    def h_grid(self, pool, dest):
        _, foil = self.oof(pool)
        fit_state, val_state, fit_pc, val_pc = self.design(pool, dest)
        preds = []
        covered = np.isfinite(foil).all(axis=1)
        for n, alpha in GRID:
            x = np.column_stack((fit_state, fit_pc[:, :n]))
            xx = np.column_stack((val_state, val_pc[:, :n]))
            preds.append(Ridge(alpha=alpha).fit(x[covered], foil[covered]).predict(xx))
        return np.stack(preds, axis=1)

    @cache
    def selected_h(self, pool, dest):
        # Even nuisance labels used in hyperparameter selection exclude its held fold.
        predictions = [self.h_grid(pool - {c}, c) for c in sorted(pool)]
        held_grid = self.combine(pool, predictions)
        _, foil = self.oof(pool)
        idx = np.nanmean(np.square(held_grid - foil[:, None]), axis=0).argmin(axis=0)
        return self.h_grid(pool, dest)[:, idx, np.arange(len(KINDS))], idx

    def corrected(self, pool, dest):
        own, foil = self.oof(pool)
        h = self.combine(pool, [self.selected_h(pool - {c}, c)[0] for c in sorted(pool)])
        direct = signed_gap(own)
        centered = np.nan_to_num(foil - h)
        constant_h = np.nanmean(foil, axis=0)
        centered_constant = np.nan_to_num(foil - constant_h)
        def coefficients(res):
            variance = np.var(res, axis=0, ddof=1)
            cov = np.cov(direct, res.T)[0, 1:]
            return np.clip(np.divide(cov, variance, out=np.zeros_like(cov), where=variance > 0), 0, 1)
        beta = coefficients(centered)
        beta_constant = coefficients(centered_constant)
        validation_own, validation_foil, dist, bal = self.raw(pool, dest)
        h_target, selected = self.selected_h(pool, dest)
        raw_adjust = np.nan_to_num(validation_foil - h_target)
        constant_adjust = np.nan_to_num(validation_foil - constant_h)
        adjustments = dict(zip(KINDS, (raw_adjust * beta).T, strict=True))
        adjustments["matched_unit"] = raw_adjust[:, 0]
        adjustments["matched_constant_h"] = constant_adjust[:, 0] * beta_constant[0]
        return dict(own=validation_own, adjustment=adjustments, distance=dist, balance=bal,
                    beta=beta, beta_constant=beta_constant, h_parameters=selected)


def estimate(value, draws, level=.95):
    return {"estimate": float(value), "interval": np.quantile(draws, [(1-level)/2, (1+level)/2]).tolist()}


def gain(base, policy, boot):
    change = base - policy
    return estimate(100 * change.mean() / base.mean(),
                    100 * change[boot].mean(axis=1) / base[boot].mean(axis=1))


def conditional_precision(base, policy, n=195):
    change = base - policy
    ratio = change.mean() / base.mean()
    influence = 100 * (change - ratio * base) / base.mean()
    se = float(influence.std(ddof=1) / np.sqrt(n))
    margin = (NormalDist().inv_cdf(.9875) + NormalDist().inv_cdf(.8)) * se
    return {"future_people": n, "two_sided_confidence": .975, "power": .80,
            "future_standard_error_pp": se, "mde_above_hypothesis_threshold_pp": margin}


def diagnostic(study, train, dev, train_d, dev_d, train_adj, dev_adj, boot):
    corrected = dev_d - dev_adj
    ratio = np.var(corrected, ddof=1) / np.var(dev_d, ddof=1)
    result = {"variance_ratio": estimate(ratio, np.var(corrected[boot], axis=1) / np.var(dev_d[boot], axis=1)),
              "mean_D_minus_Z": estimate(dev_adj.mean(), dev_adj[boot].mean(axis=1)),
              "bias_limit": float(.10 * train_d.std(ddof=1)), "subgroups": {}}
    bias = [float(abs(dev_adj.mean()))]
    for j, field in enumerate(STATE):
        cuts = np.quantile(study.state[train, j], [1/3, 2/3])
        # Ties stay together. The same training-derived bins are used on development.
        group = np.searchsorted(cuts, study.state[dev, j], side="right")
        summaries = []
        for g in range(3):
            values = dev_adj[group == g]
            summaries.append({"people": len(values), "mean": float(values.mean()) if len(values) else None})
            if len(values) >= 30:
                bias.append(abs(float(values.mean())))
        result["subgroups"][field] = {"training_cutpoints": cuts.tolist(), "tertiles": summaries}
    result["max_abs_eligible_bias"] = max(bias)
    result["passes_bias_limit"] = max(bias) <= result["bias_limit"]
    fit, val, pc, vc = study.design(ALL, DEV)
    x = np.column_stack((fit, pc))
    xx = np.column_stack((val, vc))
    mean_loss = np.square(dev_adj - train_adj.mean())
    result["residual_predictability"] = {}
    for name, predictor in (("linear", Ridge(alpha=10)),
                            ("nonlinear", ExtraTreesRegressor(n_estimators=128, min_samples_leaf=15,
                                                            max_features=1., random_state=831, n_jobs=1))):
        errors = np.square(dev_adj - predictor.fit(x, train_adj).predict(xx))
        diff = mean_loss - errors
        result["residual_predictability"][name] = estimate(diff.mean(), diff[boot].mean(axis=1))
    result["passes_predictability"] = all(v["interval"][0] <= 0 for v in result["residual_predictability"].values())
    result["passes_variance"] = result["variance_ratio"]["interval"][1] < 1
    return result


def soft_multitask_scores(x, xx, teacher, forms):
    """Two-action adaptation of Meng §4.3; BFI regression replaces class CE."""
    import torch
    from torch import nn
    torch.set_num_threads(2)
    centers = forms.mean(axis=1, keepdims=True)
    scales = np.sqrt(forms.var(axis=1, ddof=1).mean(axis=0))
    midpoint = ((forms - centers) / scales).mean(axis=0)
    features, test_features, soft, outcome = [torch.as_tensor(arr, dtype=torch.float32)
        for arr in (x, xx, expit(teacher / .5), midpoint)]
    scores = {}
    for label, weight in (("soft_only", 0.), ("soft_plus_aux", .5)):
        torch.manual_seed(7109)
        trunk = []
        width = x.shape[1]
        for _ in range(4):
            trunk.extend([nn.Linear(width, 256), nn.ReLU(), nn.Dropout(.1)])
            width = 256
        model = nn.ModuleDict({"trunk": nn.Sequential(*trunk), "action": nn.Linear(256, 1),
                               "outcome": nn.Linear(256, midpoint.shape[1])})
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        for _ in range(50):
            for batch in torch.randperm(len(x)).split(64):
                state = model["trunk"](features[batch])
                logit = model["action"](state).flatten()
                objective = nn.functional.binary_cross_entropy_with_logits(logit, soft[batch])
                auxiliary = nn.functional.mse_loss(model["outcome"](state), outcome[batch])
                optimizer.zero_grad()
                (objective + weight * auxiliary).backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            scores[label] = model["action"](model["trunk"](test_features)).flatten().numpy()
    return scores


def summarize(study):
    train, dev = study.pool_ids(ALL), study.ids[DEV]
    splits = []
    for c in sorted(ALL):
        splits.append(study.corrected(ALL - {c}, c))
        print(f"Completed outer training fold {c + 1}/5", flush=True)
    holdout = study.corrected(ALL, DEV)
    train_own = study.combine(ALL, [s["own"] for s in splits])
    own = holdout["own"]
    d_train, d_dev = signed_gap(train_own), signed_gap(own)
    a_train = {name: study.combine(ALL, [s["adjustment"][name] for s in splits]) for name in holdout["adjustment"]}
    boot = sample_people(len(dev))
    fixed = 1 + np.argmin(train_own[:, 1:].mean(axis=0))
    losses = {"fixed": own[:, fixed], "always_ideal": own[:, 1], "always_ought": own[:, 2],
              "no_second": own[:, 0], "random_action_expected": own[:, 1:].mean(axis=1),
              "hindsight_on_mean_form_loss": own[:, 1:].min(axis=1)}
    picks = {}
    def policy(name, score):
        ideal = score >= 0
        picks[name] = int(ideal.sum())
        losses[name] = np.where(ideal, own[:, 1], own[:, 2])
    fit_state, dev_state, _, _ = study.design(ALL, DEV)
    vector = lexical()
    lexical_fit = hstack([vector.fit_transform(study.text[0, train]), fit_state], format="csr")
    lexical_dev = hstack([vector.transform(study.text[0, dev]), dev_state], format="csr")
    semantic_fit = np.column_stack((study.embedding[train], fit_state))
    semantic_dev = np.column_stack((study.embedding[dev], dev_state))
    quant_limit = np.quantile(abs(d_train), .99)
    quant_step = quant_limit / 10
    quantization = {}
    quantized = {}
    for name, target in (("direct", d_train), ("matched", d_train - a_train["matched"])):
        quantized[name] = np.clip(np.rint(target / quant_step), -10, 10) * quant_step
        quantization[name] = {"clipped_fraction": float(np.mean(abs(target) > quant_limit)),
                              "mean_abs_error": float(np.mean(abs(quantized[name] - target)))}
    permuted = d_train.copy()
    cuts = np.quantile(study.cost[train], [1/3, 2/3])
    groups = np.searchsorted(cuts, study.cost[train], side="right")
    rng = np.random.default_rng(8827)
    for g in np.unique(groups):
        mask = groups == g
        permuted[mask] = rng.permutation(permuted[mask])
    for label, x, xx in (("lexical", lexical_fit, lexical_dev), ("embedding", semantic_fit, semantic_dev)):
        targets = {"direct": d_train, **{k: d_train - v for k, v in a_train.items()}}
        targets.update({f"{name}_21_centers": values for name, values in quantized.items()})
        targets["permuted_direct"] = permuted
        for name, target in targets.items():
            score = Ridge(alpha=10).fit(x, target).predict(xx)
            policy(f"{label}_{name}", score)
        # Reconstitute the fitted mean before thresholding a mean-centered target.
        centered = Ridge(alpha=10).fit(x, d_train - d_train.mean()).predict(xx) + d_train.mean()
        policy(f"{label}_centered_direct", centered)
        for name, weights in (("sign", None), ("weighted_sign", abs(d_train) / abs(d_train).mean())):
            classifier = LogisticRegression(C=1., max_iter=500, random_state=61)
            score = classifier.fit(x, d_train >= 0, sample_weight=weights).decision_function(xx)
            policy(f"{label}_{name}", score)
        # Two fractional labels give the binary soft CE of the loss teacher. No auxiliary head.
        from scipy.sparse import issparse
        stack = vstack if issparse(x) else np.vstack
        x_double = stack((x, x))
        positive = expit(d_train / .5)
        classifier = LogisticRegression(C=1., max_iter=500, random_state=61)
        score = classifier.fit(x_double, np.r_[np.ones(len(train)), np.zeros(len(train))],
                               sample_weight=np.r_[positive, 1-positive]).decision_function(xx)
        policy(f"{label}_soft_teacher_without_auxiliary", score)
    for name, score in soft_multitask_scores(semantic_fit, semantic_dev, d_train, study.forms[:, train]).items():
        policy(f"meng_embedding_{name}", score)
    for name, sl in (("length_only", slice(5, 7)), ("anchors_and_lengths", slice(0, 7))):
        policy(name, Ridge(alpha=10).fit(fit_state[:, sl], d_train).predict(dev_state[:, sl]))
    policies = {name: {"mse": float(loss.mean()), "vs_fixed_percent": gain(losses["fixed"], loss, boot)}
                for name, loss in losses.items()}
    for name, count in picks.items():
        policies[name]["ideal_choices"] = count
    def matching_stats(distance, balance):
        return {name: {"full_three_donors": int(np.isfinite(distance[:, k]).sum()),
                       "distance_quantiles_10_50_90": np.nanquantile(distance[:, k], [.1,.5,.9]).tolist(),
                       "mean_abs_standardized_discrepancy": dict(zip(STATE, np.nanmean(balance[:, k], axis=0).tolist()))}
                for k, name in enumerate(KINDS)}
    diagnostics = {name: diagnostic(study, train, dev, d_train, d_dev, a_train[name],
                                    holdout["adjustment"][name], boot) for name in KINDS}
    for name in KINDS:
        diagnostics[name]["training_oof_variance_ratio_descriptive"] = float(
            np.var(d_train - a_train[name], ddof=1) / np.var(d_train, ddof=1))
    contrasts = {}
    for label in ("lexical", "embedding"):
        target = losses[label + "_matched"]
        contrasts[label] = {against: gain(losses[against], target, boot) for against in
                            ("fixed", label+"_direct", label+"_random", label+"_far", label+"_weighted_sign")}
    compared = ("fixed", "always_ideal", "always_ought", "lexical_direct", "embedding_direct",
                "lexical_weighted_sign", "embedding_weighted_sign", "lexical_soft_teacher_without_auxiliary",
                "embedding_soft_teacher_without_auxiliary", "meng_embedding_soft_only",
                "meng_embedding_soft_plus_aux", "length_only", "anchors_and_lengths")
    strongest = min(compared, key=lambda name: losses[name].mean())
    required = diagnostics["matched"]
    gate = dict(bias=required["passes_bias_limit"], residual=required["passes_predictability"],
                variance=required["passes_variance"], lexical_beats_fixed=contrasts["lexical"]["fixed"]["estimate"] > 0,
                lexical_beats_direct=contrasts["lexical"]["lexical_direct"]["estimate"] > 0)
    return {
        "train_people": len(train), "dev_people": len(dev), "locked_outcomes_evaluated": False,
        "scorer": "Pooled TF-IDF ridge shared across both actions and both item forms; equal total training weight per person. Published facet order, same seven controls, full cap-40 Twin sample.",
        "folds": "Five fixed KFold training folds. For each outer target all predictors, vocabulary, scales, donors, PCA, h training targets, h hyperparameter selection and beta exclude every outer target author. Dev nuisance donors come only from the training set. For beta, h for an inner held fold is fitted on regenerated OOF F in its complement, tuning h there with regenerated fold-restricted labels.",
        "bootstrap": "10000 paired person draws, seed 42, 95% percentile limits conditional on fits and donor realization. Development diagnostics, not confirmatory.",
        "student_features": "Seed lexical TF-IDF or L2-normalized frozen embedding, each plus the same five standardized anchors and two visible lengths. Across target variants each student uses exactly the same design and ridge alpha=10.",
        "meng_adaptation": "Four-layer shared 256-wide ReLU trunk, dropout .1, BCE to sigmoid(D/.5), auxiliary MSE on standardized ten-facet midpoint with coefficient .5. Matched architecture/initialization and data order with auxiliary coefficient zero. Adam .001, 50 epochs, batch 64, one seed 7109. Frozen first-text MiniLM and the same visible anchors and lengths; local continuous-outcome adaptation, not a replication of the publication's benchmarks.",
        "quantization": {"number_of_centers": 21, "train_D_abs_p99": float(quant_limit),
                         "half_to_even_nearest_center": True, "training_targets": quantization},
        "permutation": {"seed": 8827, "training_shared_budget_tertile_cuts": cuts.tolist(),
                        "training_bin_counts": np.bincount(groups, minlength=3).tolist()},
        "tuning": {"h_grid_components_alpha": GRID, "rule": "Minimize inner held-out F prediction MSE for each donor rule; ties follow grid order."},
        "donors": "Three distinct eligible training authors per recipient. Same donor supplies ideal and ought at the recipient's capped length. Match or maximize standardized RMS distance across five anchors and two lengths. Random samples uniformly without replacement, seeded by author. Fallback D when fewer than three donors.",
        "training_utility_sd": float(d_train.std(ddof=1)), "dev_utility_sd": float(d_dev.std(ddof=1)),
        "train_fixed_action": VIEWS[fixed], "number_of_cached_fold_evaluations": study.raw_count,
        "final_h_parameters": {k: GRID[i] for k, i in zip(KINDS,holdout["h_parameters"])},
        "final_beta": dict(zip(KINDS,holdout["beta"].tolist())), "final_constant_h_beta": holdout["beta_constant"].tolist(),
        "outer_oof_betas": [s["beta"].tolist() for s in splits],
        "coverage_training": matching_stats(study.combine(ALL,[s["distance"] for s in splits]),
                                            study.combine(ALL,[s["balance"] for s in splits])),
        "coverage_dev": matching_stats(holdout["distance"], holdout["balance"]), "calibration": diagnostics,
        "dev_policies": policies, "matched_gain_against": contrasts, "strongest_screened_control": strongest,
        "lexical_matched_gain_against_strongest_screened_control_percent": gain(losses[strongest],losses["lexical_matched"],boot),
        "lexical_matched_precision_conditional_on_fits": {
            "versus_strongest_screened_control": conditional_precision(losses[strongest], losses["lexical_matched"]),
            "versus_ordinary_lexical": conditional_precision(losses["lexical_direct"], losses["lexical_matched"])},
        "gate": gate, "all_computed_gate_conditions_pass": all(gate.values()),
        "limitations": ["One development split and one random-donor seed. Intervals condition on training and donor selection.",
                        "The fixed-prompt and confidence policies are outside this run. The local Meng adaptation has a single training seed and continuous outcomes.",
                        "Distance-threshold sensitivity, different donor pools per action, donor-by-ownership interaction and prompt-order control are outside this run."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = NestedStudy(args.source, args.encoder)
    result = summarize(study)
    # Dataset digest covers bytes only, including identifiers needed for the development filter.
    def digest(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    import scipy
    import sklearn
    import torch
    import transformers
    result.update(source_sha256=digest(args.source), encoder=MODEL_ID, encoder_revision=REVISION,
                  encoder_weights_sha256=digest(args.encoder / "model.safetensors"),
                  encoder_tokenizer_sha256=digest(args.encoder / "tokenizer.json"),
                  packages={k.__name__:k.__version__ for k in (np,scipy,sklearn,torch,transformers)})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
