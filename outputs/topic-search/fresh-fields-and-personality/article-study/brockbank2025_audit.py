"""Verify Brockbank et al. (2025) Experiment 2 using its pinned public ZIP.

Run with the archive path to print aggregate JSON. Participant keys, text and
scale values are neither saved nor printed. No predictive test is run.
"""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


COMMIT = "83436710c509e9d226cbafc9b9a7a50461b18e6c"
REPO = "https://github.com/erik-brockbank/deep_conversations_cogsci2025"
ARCHIVE = f"https://codeload.github.com/erik-brockbank/deep_conversations_cogsci2025/zip/{COMMIT}"
ARCHIVE_SHA256 = "4a1eb7f8a08c76ed00d3c70d0dc7286cffb7ba426f6ef4144afe7581c28ec700"
EXPERIMENT = "experiments/experiment_2/js"
SCORES = "data/experiment_2/scale_data_processed.csv"
ANSWERS = "data/experiment_2/text_data_processed.csv"
SCALE_SOURCE = "stimuli/introspection_scales/introspection_scales.csv"
QUESTION_SOURCE = f"{EXPERIMENT}/question_bank.js"
BFI_APPENDIX = "https://jenni.uchicago.edu/econ-psych-traits/John_Srivastava_1995_big5.pdf#page=32"
BFI_WORDING_SHA256 = "bcf02c1576eae5003faa25ca7206dd39e62ddae1d8cb61dcf2a7476e93eb24ad"
WORD = re.compile(r"\b\w+\b")
BUDGET = 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def read_js_array(data):
    literal = data.decode("utf-8").split("=", 1)[1].strip().removesuffix(";")
    return json.loads(re.sub(r",\s*\]$", "]", literal))


def group_rows(rows):
    people = defaultdict(list)
    for row in rows:
        people[row["subjectID"]].append(row)
    return people


def questionnaire(archive_files):
    items = {
        row["scale_id"]: row for row in read_csv(archive_files[SCALE_SOURCE])
        if row["category"] == "personality"
    }
    require(set(items) == {str(number) for number in range(20, 64)}, "Unexpected BFI item IDs")
    require({item["source"] for item in items.values()} == {"John & Srivastava, 1999"},
            "Unexpected BFI item provenance")
    require(all(item["scale_text"].startswith("I see myself as someone who...")
                for item in items.values()), "Unexpected BFI item wording")
    rows = [row for row in read_csv(archive_files[SCORES]) if row["scaleCategory"] == "personality"]
    for row in rows:
        source = items[row["scaleID"]]
        require(row["scaleText"] == source["scale_text"], "A trial does not match the BFI item wording")
        require((row["scaleTextMin"], row["scaleTextMax"]) == (source["scale_min"], source["scale_max"]),
                "A trial does not match the BFI response anchors")
        value = float(row["response"])
        require(0 <= value <= 100 and value.is_integer(), "An invalid BFI slider response was found")
    people = group_rows(rows)
    require(all(len(trials) == 44 and {row["scaleID"] for row in trials} == set(items)
                for trials in people.values()), "Incomplete or duplicate BFI trials")
    item_texts = [f"{index}:{items[str(index + 19)]['scale_text']}" for index in range(1, 45)]
    wording_hash = digest("\n".join(item_texts))
    # Fingerprint of the item order cross-checked against the published BFI appendix.
    require(wording_hash == BFI_WORDING_SHA256, "The wording or order of the verified BFI items changed")
    return people, wording_hash


def responses(archive_files):
    bank = {row["question_id"]: row for row in read_js_array(archive_files[QUESTION_SOURCE])}
    require(Counter(row["category"] for row in bank.values()) == {"personal": 6, "small talk": 6},
            "Unexpected question pool")
    rows = read_csv(archive_files[ANSWERS])
    for row in rows:
        source = bank[row["questionID"]]
        require(row["questionCategory"] == source["category"] and row["questionText"] == source["question"],
                "A trial does not match the question deployed in Experiment 2")
        require(bool(row["response"].strip()), "Blank prose response")
    require({row["questionID"] for row in rows} == set(bank), "Missing a question from the pool")
    people = group_rows(rows)
    for trials in people.values():
        require(len({row["questionID"] for row in trials}) == 6, "Unexpected number of distinct trials")
        require(Counter(row["questionCategory"] for row in trials) == {"personal": 3, "small talk": 3},
                "Unexpected number of trials per question type")
    return people


def ordered_word_groups(person, rows):
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["questionCategory"]].append(row)
    for category, trials in by_type.items():
        by_type[category] = sorted(trials, key=lambda row: digest(f"action-v1|{person}|{row['questionID']}"))
    personal = by_type["personal"]
    small_talk = by_type["small talk"]
    groups = (personal[:1], small_talk[:1], personal[1:], small_talk[1:])
    return [[word for row in group for word in WORD.findall(row["response"])] for group in groups]


def participant_splits(people):
    ranked = sorted(people, key=lambda person: digest(f"lock-v1|{person}"))
    return {"development_fit": ranked[:112], "development_validate": ranked[112:150], "blind": ranked[150:]}


def coverage(people):
    result = {}
    for name, participants in participant_splits(people).items():
        words = [list(map(len, ordered_word_groups(person, people[person]))) for person in participants]
        result[name] = {
            "people": len(participants),
            "eligible_at_30_words_per_view": sum(
                min(seed_personal + seed_small_talk, personal, small_talk) >= BUDGET
                for seed_personal, seed_small_talk, personal, small_talk in words
            ),
            "eligible_at_30_words_with_15_from_each_seed_genre": sum(
                min(seed_personal, seed_small_talk) >= BUDGET // 2 and min(personal, small_talk) >= BUDGET
                for seed_personal, seed_small_talk, personal, small_talk in words
            ),
        }
    return result


def read_pinned_archive(archive, paths):
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA256,
            f"Use the pinned archive at {ARCHIVE}")
    with ZipFile(archive) as source:
        require(source.comment.decode("ascii") == COMMIT, "Unexpected archive commit")
        prefix = f"deep_conversations_cogsci2025-{COMMIT}"
        return {path: source.read(f"{prefix}/{path}") for path in paths}


def audit(archive):
    files = read_pinned_archive(archive, (ANSWERS, SCORES, SCALE_SOURCE, QUESTION_SOURCE, "LICENSE"))
    require(files["LICENSE"].startswith(b"MIT License"), "Unexpected repository license text")
    scale_people, wording_hash = questionnaire(files)
    text_people = responses(files)
    require(set(scale_people) == set(text_people) and len(text_people) == 188,
            "Text and self-report participants do not join one-to-one")
    return {
        "source": {
            "repository_commit_url": f"{REPO}/tree/{COMMIT}",
            "archive_url": ARCHIVE,
            "archive_sha256": ARCHIVE_SHA256,
            "commit": COMMIT,
            "file_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
            "repository_license": "MIT; this does not establish participant consent for cloud transfer",
        },
        "self_report": {
            "joined_people": len(scale_people),
            "all_text_and_questionnaire_participants_match": True,
            "nonblank_personality_trials": sum(map(len, scale_people.values())),
            "unique_bfi_items_per_person": 44,
            "item_order": "canonical BFI item 1–44 corresponds to release scaleID 20–63; lookup uses ID and wording, not trial order",
            "item_wording_and_numbering_sha256": wording_hash,
            "item_source": "John & Srivastava, 1999, as tagged in the experiment scale bank",
            "canonical_bfi_appendix": BFI_APPENDIX,
            "response_format": "0–100 slider in steps of one from Strongly disagree to Strongly agree, distinct from Twin 1–5 Likert",
        },
        "text": {
            "nonblank_responses": sum(map(len, text_people.values())),
            "question_pool_by_type": {"personal": 6, "small talk": 6},
            "unique_questions_per_person_by_type": {"personal": 3, "small talk": 3},
            "trial_questions_match_deployed_question_bank_by_id_type_and_wording": True,
        },
        "view_design": {
            "assignment": "Hash participant and question key within prompt type. Seed uses the first personal and first small-talk answers; each action reveals the other two answers of one prompt type.",
            "budget": "First 30 regex words per view; eligibility requires sufficient length in all three views. Exact model token counts require a model-specific check.",
            "partition_coverage": coverage(text_people),
        },
        "attestation": "Counts and provenance only. No person identifiers, responses, questionnaire values or predictive test results are included.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"Pinned archive from {ARCHIVE}")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
