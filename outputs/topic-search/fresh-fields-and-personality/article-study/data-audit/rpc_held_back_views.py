"""Verify label-free, fold-isolated held-back texts in RealPersonaChat v1.0.0."""

import argparse
import hashlib
import json
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

from realpersonachat_audit import EXPECTED_ARCHIVE


ATTESTATION = "Counts only; no questionnaire outcomes, source texts or participant IDs exported."


def fixed_hash(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text) if char.isalnum())


def trigrams(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def overlaps(piece, profile_grams):
    chunks = trigrams(piece)
    if not chunks:
        return False
    return any(len(chunks & section) / min(len(chunks), len(section)) >= 0.6
               for section in profile_grams if section)


def audit(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        persona_file = next(name for name in names if name.endswith("/interlocutors.json"))
        raw = json.loads(archive.read(persona_file))
        personas = {key: value["persona"] for key, value in raw.items()}
        del raw
        ordered_ids = sorted(personas, key=lambda key: fixed_hash("rpc-temperament-pilot-v1", key))
        partitions = {
            "train": ordered_ids[:150],
            "development": ordered_ids[150:185],
            "held_out": ordered_ids[185:],
        }
        by_person = {key: split for split, keys in partitions.items() for key in keys}
        views = {}
        all_grams = {}
        for key, sentences in personas.items():
            assert len(sentences) == 10
            ordered = sorted(range(10), key=lambda index: fixed_hash("rpc-views-v1", key, index))
            normalized = [normalize(sentences[index]) for index in ordered]
            views[key] = (sum(map(len, normalized[:4])), sum(map(len, normalized[4:8])))
            all_grams[key] = [trigrams(text) for text in normalized]
        choices = {view: {} for view in (32, 48, 64)}
        sessions = Counter()
        for name in names:
            if "/dialogues/" not in name or not name.endswith(".json"):
                continue
            dialogue = json.loads(archive.read(name))
            left, right = dialogue["interlocutors"]
            if by_person[left] != by_person[right]:
                continue
            utterances = dialogue["utterances"]
            assert all(item["interlocutor_id"] in {left, right} for item in utterances)
            for key in (left, right):
                sessions[key] += 1
                own = [normalize(item["text"]) for item in utterances if item["interlocutor_id"] == key]
                own_length = sum(len(text) for text in own if len(text) >= 4
                                 and not overlaps(text, all_grams[key]))
                for budget, selected in choices.items():
                    if min(views[key]) < budget or own_length < budget:
                        continue
                    candidate = fixed_hash("rpc-dialogue-v1", key, dialogue["dialogue_id"])
                    if key not in selected or candidate < selected[key]:
                        selected[key] = candidate
    return {
        "attestation": ATTESTATION,
        "unit": "normalized Unicode letter/number characters; verify with each model tokenizer before evaluation",
        "seed_source": "four persona statements assigned by fixed author-salted hash over original indices",
        "held_back_self_source": "four disjoint persona statements from the same ordering",
        "held_back_dialogue_source": "own utterances from a different conversation; partner in same fold; exclude text with >=60% trigram containment against any of ten self-statements",
        "session_choice": "smallest author-salted hash of eligible dialogue IDs",
        "partition_coverage": {
            split: {
                "people": len(keys),
                "with_at_least_one_same_fold_session": sum(bool(sessions[key]) for key in keys),
                "fully_eligible_by_equal_character_budget": {
                    str(budget): sum(key in selected for key in keys)
                    for budget, selected in choices.items()
                },
            }
            for split, keys in partitions.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != EXPECTED_ARCHIVE:
        raise ValueError(f"Unexpected v1.0.0 source archive sha256: {digest}")
    report = audit(args.archive)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
