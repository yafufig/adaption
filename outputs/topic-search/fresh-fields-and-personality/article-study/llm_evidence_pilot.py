"""Rescore published GPT-4o item predictions and frozen local Qwen vectors on Brockbank dev.

Run with the pinned Brockbank archive, local Qwen GGUF and compiled llm_last_hidden.cpp.
Qwen reads exactly the same two strings as its lexical comparator. Native GPT conditions
retain the three original uncapped questions/answers per genre. No model calls leave this host.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

from brockbank2025_audit import (
    ANSWERS, ARCHIVE_SHA256, BUDGET, COMMIT, WORD, group_rows, ordered_word_groups,
    participant_splits, read_csv, read_pinned_archive,
)
from scorer_sensitivity import brockbank_views, form_scores, per_person, signed_groups, summarize
from sibling_pilot import FOLD_SEED, common_anchor_controls, sample_people, scaled_change

PRED = "data/gpt_predictions/deep_shallow_contrast/gpt-4o/model_predictions.csv"
PROMPTS = "models/gpt_predictions/prompts.py"
GENRES = ("personal", "small talk")
MODEL = "gpt-4o-2024-08-06"
MODEL_SHA = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
RIDGE_ALPHA = 10


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def participants(archive):
    files = read_pinned_archive(archive, (ANSWERS, PRED, PROMPTS))
    groups = group_rows(read_csv(files[ANSWERS]))
    parts = participant_splits(groups)
    people = []
    for split in ("development_fit", "development_validate"):
        eligible = []
        for person in parts[split]:
            a, b, p, s = ordered_word_groups(person, groups[person])
            if min(len(a) + len(b), len(p), len(s)) >= BUDGET:
                eligible.append(person)
        people.extend(eligible)
    assert len(people) == 131
    # Match the order of the pre-existing train/dev loader, excluding all blind people.
    return files, {person: idx for idx, person in enumerate(people)}


def verify_prompt(row, fragments):
    # Reconstruct the released prompt using only permitted question/answer/scale fields.
    def quoted(tag, field):
        return fragments["USER_PROMPT_" + tag] + '"' + row[field] + '"\n'

    chunks = []
    for n in range(1, 4):
        suffix = "" if n == 1 else "_CONTINUATION"
        chunks.extend((quoted("QUESTION_TEXT" + suffix, f"questionText_{n}"),
                       quoted("QUESTION_RESPONSE" + suffix, f"questionResponse_{n}")))
    chunks.extend((quoted("SCALE_TEXT", "scaleText"), fragments["USER_PROMPT_SCALE_ENDPOINTS"],
                   quoted("SCALE_MIN", "scaleTextMin"), quoted("SCALE_MAX", "scaleTextMax"),
                   fragments["USER_PROMPT_SCALE_RESPONSE"]))
    if "".join(chunks) != row["scaleResponseUserPrompt"]:
        raise ValueError("An archived prompt differs from the outcome-free reconstruction")


def native_data(archive, items):
    files, people = participants(archive)
    module = ast.parse(files[PROMPTS].decode())
    fragments = {a.targets[0].id: ast.literal_eval(a.value)
                 for a in module.body if isinstance(a, ast.Assign)}
    predicted = np.full((len(people), 2, 44), np.nan)
    texts = np.full((len(people), 2), None, dtype=object)
    words = np.zeros((len(people), 2), dtype=int)
    attempts = Counter()
    for row in csv.DictReader(io.StringIO(files[PRED].decode("utf-8-sig"), newline="")):
        if row["subjectID"] not in people or row["scaleCategory"] != "personality":
            continue
        i = people[row["subjectID"]]
        v = GENRES.index(row["scaleResponseEvidence"])
        j = int(row["scaleID"]) - 20
        assert 0 <= j < 44 and np.isnan(predicted[i, v, j])
        assert row["scaleResponsePredictionSuccess"] == "1"
        assert row["scaleResponsePredictionSource"] == MODEL
        assert row["scaleResponsePredictionExperimentID"] == "deep_shallow_contrast"
        assert all(row[f"questionCategory_{n}"] == GENRES[v] for n in range(1, 4))
        # One join check per released row, after split filtering. Never used as a model feature.
        assert np.isclose(1 + float(row["scaleResponse"]) / 25, items[i, j])
        verify_prompt(row, fragments)
        predicted[i, v, j] = 1 + float(row["scaleResponsePrediction"]) / 25
        attempts[int(row["scaleResponsePredictionAttempt"])] += 1
        doc = "\n".join(row[f"{f}_{n}"] for n in range(1, 4)
                        for f in ("questionText", "questionResponse"))
        if texts[i, v] is not None:
            assert doc == texts[i, v]
        else:
            texts[i, v] = doc
            words[i, v] = sum(len(WORD.findall(row[f"questionResponse_{n}"])) for n in range(1, 4))
    assert np.isfinite(predicted).all() and (predicted >= 1.04).all() and (predicted <= 5).all()
    return predicted, texts, {"model_snapshot": MODEL, "prediction_file_sha256": hashlib.sha256(files[PRED]).hexdigest(),
                              "verified_item_prompts": int(predicted.size), "attempt_counts": dict(attempts),
                              "dev_median_answer_words_by_action": dict(zip(GENRES, np.median(words[96:], axis=0).tolist()))}


def qwen_docs(views):
    docs = views.ravel().tolist()
    assert all(len(s.split()) == 60 and "\n" not in s for s in docs)
    return [docs[0], docs[0]] + docs


def unpack_vectors(raw, n_docs):
    d = struct.unpack_from("=i", raw)[0]
    assert d == 2560
    dt = np.dtype([("n", "=i4"), ("v", "=f4", d)])
    records = np.frombuffer(raw, dtype=dt, offset=4)
    assert len(records) == n_docs and np.isfinite(records["v"]).all()
    assert np.array_equal(records["v"][0], records["v"][1])
    assert np.array_equal(records["v"][1], records["v"][2])
    matrix = records["v"][2:].astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    assert (norms > 0).all()
    return (matrix / norms).reshape(-1, 2, d), records["n"][2:].reshape(-1, 2)


def text_forecast(texts, fit, evaluate, y, dense):
    if dense:
        train_features = texts[fit].reshape(len(fit) * 2, -1)
        eval_features = texts[evaluate].reshape(len(evaluate) * 2, -1)
    else:
        vocabulary = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=15000, sublinear_tf=True)
        train_features = vocabulary.fit_transform(texts[fit].ravel())
        eval_features = vocabulary.transform(texts[evaluate].ravel())
    model = Ridge(alpha=RIDGE_ALPHA).fit(train_features, np.repeat(y, 2, axis=0),
                                         sample_weight=np.full(2 * len(fit), 0.5))
    return model.predict(eval_features).reshape(len(evaluate), 2, -1)


def losses_for_fold(fit, evaluate, forms, anchors, bounded, native, gpt_forms, qwen):
    centers = forms[:, fit].mean(axis=1, keepdims=True)
    scales = np.sqrt(forms[:, fit].var(axis=1, ddof=1).mean(axis=0))
    midpoint = ((forms[:, fit] - centers) / scales).mean(axis=0)
    outcomes = (forms[:, evaluate] - centers) / scales
    base = LinearRegression().fit(anchors[fit], midpoint)
    residual = midpoint - base.predict(anchors[fit])
    offset = base.predict(anchors[evaluate])[:, None, :]
    # GPT item predictions are collapsed to ONE common forecast per facet and action.
    # Shape prior to collapse: form, person, action, facet.
    gpt_common = ((gpt_forms - centers[:, :, None, :]) / scales).mean(axis=0)
    fit_gpt = gpt_common[fit].reshape(2 * len(fit), -1)
    # Pool both genres. Fit one slope and intercept per facet to predict anchor residual.
    slopes, intercepts = [], []
    for j in range(midpoint.shape[1]):
        head = LinearRegression().fit(fit_gpt[:, j:j+1], np.repeat(residual[:, j], 2))
        slopes.append(head.coef_[0])
        intercepts.append(head.intercept_)
    forecasts = {
        "anchor_only": np.repeat(offset, 2, axis=1),
        "native_GPT_raw_text_only": gpt_common[evaluate],
        "native_GPT_calibrated_with_anchors": offset + intercepts + gpt_common[evaluate] * slopes,
        "native_TFIDF_with_anchors": offset + text_forecast(native, fit, evaluate, residual, False),
        "bounded_TFIDF_with_anchors": offset + text_forecast(bounded, fit, evaluate, residual, False),
    }
    if qwen is not None:
        forecasts["bounded_Qwen_last_token_with_anchors"] = offset + text_forecast(qwen, fit, evaluate, residual, True)
    tables = {}
    for method, common in forecasts.items():
        assert common.shape == (len(evaluate), 2, 10)
        tables[method] = np.square(outcomes[:, :, None] - common[None]).mean(axis=3)
    return tables


def audit(archive, embeddings=None):
    views, items, train, initial, costs = brockbank_views(archive)
    raw_gpt, native, metadata = native_data(archive, items)
    fit, dev = np.flatnonzero(train), np.flatnonzero(~train)
    assert [len(fit), len(dev)] == [96, 35]
    group = signed_groups(alternative=False)
    forms = form_scores(items, group)
    gpt = form_scores(raw_gpt.reshape(-1, 44), group).reshape(2, len(items), 2, 10)
    anchors = common_anchor_controls(items, initial, costs)[:, :5]
    inputs = (forms, anchors, views, native, gpt, embeddings)
    held = losses_for_fold(fit, dev, *inputs)
    oof = {method: np.empty((2, len(fit), 2)) for method in held}
    for a, b in KFold(5, shuffle=True, random_state=FOLD_SEED).split(fit):
        tables = losses_for_fold(fit[a], fit[b], *inputs)
        for method, table in tables.items():
            oof[method][:, b] = table
    persons = {}
    methods = {}
    fixed_actions = {method: int(table.mean(axis=(0, 1)).argmin()) for method, table in oof.items()}
    for method, table in held.items():
        choice = fixed_actions[method]
        people = per_person(table, choice)
        signs = table.argmin(axis=2)
        assert np.allclose(people[2] - people[1],
                           (signs[0] != signs[1]) * np.abs(np.diff(table, axis=2)[:, :, 0]).mean(axis=0))
        persons[method] = people
        methods[method] = {"oof_fixed": GENRES[choice], "mean_fixed_MSE": float(people[0].mean()),
                           "mean_same_MSE": float(people[1].mean()), "mean_cross_MSE": float(people[2].mean()),
                           "discordant_people": int((signs[0] != signs[1]).sum()), **summarize(people)}
    comparisons = {}
    pairs = [("native_GPT_calibrated_with_anchors", "native_TFIDF_with_anchors")]
    if embeddings is not None:
        pairs.append(("bounded_Qwen_last_token_with_anchors", "bounded_TFIDF_with_anchors"))
    sample = sample_people(len(dev))
    for model, lexical in pairs:
        comp = {}
        # Evaluate both on the same training-chosen action and scale the paired loss change.
        fixed = fixed_actions[lexical]
        ref = held[lexical][:, :, fixed].mean(axis=0)
        lm = held[model][:, :, fixed].mean(axis=0)
        comp["fixed_action"] = GENRES[fixed]
        comp["LM_relative_MSE_gain_over_TFIDF_on_same_fixed_action_percent"] = scaled_change(ref, ref - lm, sample)
        gap_m = persons[model][2] - persons[model][1]
        gap_l = persons[lexical][2] - persons[lexical][1]
        comp["LM_minus_TFIDF_gap_pp_on_common_TFIDF_risk_denominator"] = scaled_change(ref, gap_m - gap_l, sample)
        comparisons[model] = comp
    return {"scope": "Development only; paired participant bootstrap 95% intervals conditional on fitted scorers and policies. Same 35 people in all tables. Native and bounded views are separate interventions.",
            "commit": COMMIT, "archive_sha256": ARCHIVE_SHA256, "training_people": len(fit),
            "dev_people": len(dev), "closed_people_evaluated": 0, "paid_model_calls": 0,
            "native": metadata, "methods": methods, "paired_comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reader", type=Path)
    args = parser.parse_args()
    embeddings, qwen = None, None
    if args.model is not None or args.reader is not None:
        assert args.model is not None and args.reader is not None and sha(args.model) == MODEL_SHA
        views, *_ = brockbank_views(args.archive)
        docs = qwen_docs(views)
        payload = ("\n".join(docs) + "\n").encode()
        raw = subprocess.run([str(args.reader.resolve()), str(args.model)], input=payload,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
        embeddings, counts = unpack_vectors(raw, len(docs))
        qwen = {"gguf_sha256": MODEL_SHA, "reader_source_sha256": sha(Path(__file__).with_name("llm_last_hidden.cpp")),
                "llama_build": subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=True).stderr.strip(),
                "reader_sha256": sha(args.reader), "inputs_sha256": hashlib.sha256(payload).hexdigest(),
                "binary_vectors_sha256": hashlib.sha256(raw).hexdigest(),
                "dimensions": embeddings.shape[-1], "dev_median_tokens_by_action": dict(zip(GENRES, np.median(counts[96:], axis=0).tolist())),
                "max_tokens": int(counts.max()), "word_budget": "30 common seed words + 30 continuation words; 60 per alternative, no genre label. Last token before any generated output, L2 normalized. One shared ridge, alpha 10, weight 0.5 per view."}
    report = audit(args.archive, embeddings)
    report["Qwen"] = qwen
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
