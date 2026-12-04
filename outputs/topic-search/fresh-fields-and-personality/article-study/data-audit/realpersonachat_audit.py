"""Audit RealPersonaChat and estimate text-specific temperament signal on development people."""

import argparse
import hashlib
import json
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge


EXPECTED_ARCHIVE = "9b831fe9d117f8ab5b1ce23c122393a039e468eeeaf4e7fd0404d8873ac87140"


def load_public_participants(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        persona_file = next(name for name in names if name.endswith("/interlocutors.json"))
        records = json.loads(archive.read(persona_file))
        dialogues = [name for name in names if "/dialogues/" in name and name.endswith(".json")]
        attendance = Counter()
        authored = Counter()
        utterances = 0
        for dialogue_file in dialogues:
            dialogue = json.loads(archive.read(dialogue_file))
            attendance.update(dialogue["interlocutors"])
            utterances += len(dialogue["utterances"])
            authored.update(
                item["interlocutor_id"] for item in dialogue["utterances"] if item["text"].strip()
            )
    labels = next(iter(records.values()))["personality"]
    big_five = [field for field in labels if field.startswith("BigFive_")]
    atq = [field for field in labels if field.startswith("ATQ_")]
    valid = {
        key: row
        for key, row in records.items()
        if authored[key]
        and len(row["persona"]) == 10
        and all(value.strip() for value in row["persona"])
        and all(isinstance(row["personality"].get(field), (float, int)) for field in big_five + atq)
    }
    summary = {
        "dialogues": len(dialogues),
        "utterances": utterances,
        "people_in_label_file": len(records),
        "people_with_all_5_bigfive_13_atq_persona10_own_utterances": len(valid),
        "median_dialogues_per_valid_author": statistics.median(attendance[key] for key in valid),
        "median_nonblank_utterances_per_valid_author": statistics.median(authored[key] for key in valid),
        "big_five_fields": big_five,
        "atq_fields": atq,
    }
    return valid, summary


def compare_validation_only(records, big_five, atq):
    salt = "rpc-temperament-pilot-v1:"
    ordered_ids = sorted(records, key=lambda key: hashlib.sha256((salt + key).encode()).hexdigest())
    train_ids = ordered_ids[:150]
    development_ids = ordered_ids[150:185]
    held_out_ids = ordered_ids[185:]

    def labeled_inputs(ids):
        x = [[records[key]["personality"][field] for field in big_five] for key in ids]
        y = [[records[key]["personality"][field] for field in atq] for key in ids]
        texts = ["\n".join(records[key]["persona"]) for key in ids]
        return np.asarray(x), np.asarray(y), texts

    x_train, y_train, t_train = labeled_inputs(train_ids)
    x_dev, y_dev, t_dev = labeled_inputs(development_ids)
    broad = LinearRegression().fit(x_train, y_train)
    scale = y_train.std(axis=0, ddof=1)
    resid_train = (y_train - broad.predict(x_train)) / scale
    resid_dev = (y_dev - broad.predict(x_dev)) / scale
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    x_train_text = tfidf.fit_transform(t_train)
    x_dev_text = tfidf.transform(t_dev)
    correction = Ridge(alpha=10).fit(x_train_text, resid_train)
    predicted_residual = correction.predict(x_dev_text)
    base = np.square(resid_dev).mean(axis=1)
    model = np.square(resid_dev - predicted_residual).mean(axis=1)
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(base), size=(10000, len(base)))
    changes = 100 * (1 - model[indices].mean(axis=1) / base[indices].mean(axis=1))
    return {
        "train_people": len(train_ids),
        "development_people": len(development_ids),
        "held_out_people_unscored": len(held_out_ids),
        "target": "13 ATQ subscales residualized against 5 independent Big Five domain scores",
        "method": "Character 2–5-gram TF-IDF and ridge (alpha=10) on 10 self-written persona statements",
        "domain_baseline_mse": float(base.mean()),
        "domain_and_text_mse": float(model.mean()),
        "relative_development_reduction_percent": float(100 * (1 - model.mean()/base.mean())),
        "conditional_participant_bootstrap_95_interval_percent": np.quantile(changes, [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != EXPECTED_ARCHIVE:
        raise ValueError(f"Unexpected v1.0.0 source archive sha256: {digest}")
    records, summary = load_public_participants(args.archive)
    report = {
        "source": "https://github.com/nu-dialogue/real-persona-chat/tree/v1.0.0",
        "archive_sha256": digest,
        "source_license": "CC BY-SA 4.0",
        "corpus": summary,
        "exploratory_development": compare_validation_only(
            records, summary["big_five_fields"], summary["atq_fields"]
        ),
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
