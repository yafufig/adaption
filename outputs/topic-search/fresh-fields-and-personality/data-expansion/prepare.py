"""Build independently labelled research files. See README.md for source URLs."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


def words(value):
    return re.findall(r"[^\W\d_]+", value.casefold().replace("ſ", "s"))


def split(key):
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:10], 16) % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "test")


def dump(file, data):
    file.write(json.dumps(data, ensure_ascii=False) + "\n")


def flat(element):
    return " ".join("".join(element.itertext()).replace("ſ", "s").split())


CUE = re.compile(r"\b(?:tune|tvne|toone)\s+(?:of|called)\s*[:,]?\s*(.+)", re.I)


def tune(element):
    match = CUE.search(flat(element))
    if not match:
        return ""
    name = re.split(r"[.;!?]|\b(?:licensed|licens.d|printed|written by|entred)\b", match[1], maxsplit=1, flags=re.I)[0].strip(" -:,.‘’“”")
    w = words(name)
    if not w or len(w) > 14 or re.search(r"\b(?:same|following|new tune|any tune|tune of|etc)\b|[•…]", name, re.I):
        return ""
    return name


def remove_answer(lines, answer):
    key = " ".join(words(answer))
    # Strip lines containing a literal answer, including differences in punctuation.
    return [l for l in lines if key and " " + key + " " not in " " + " ".join(words(l)) + " "]


def group_works(rows):
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    prefixes, posting, shingles = {}, defaultdict(list), []
    for i, row in enumerate(rows):
        tokens = words(row["text"])
        prefix = tuple(tokens[:12])
        if prefix in prefixes:
            merge(i, prefixes[prefix])
        prefixes[prefix] = i
        sh = set(zip(*(tokens[k:] for k in range(5))))
        # Candidate pairs share a five-word sequence seen in fewer than
        # 60 earlier texts. Confirm on the full sets to suppress shared refrains.
        candidates = set()
        for s in sh:
            if len(posting[s]) < 60:
                candidates.update(posting[s])
        for j in candidates:
            other = shingles[j]
            overlap = len(sh & other)
            if overlap >= 10 and overlap >= 0.65 * min(len(sh), len(other)):
                merge(i, j)
        shingles.append(sh)
        for s in sh:
            if len(posting[s]) < 60:
                posting[s].append(i)
    for i, row in enumerate(rows):
        row["work_group"] = rows[root(i)]["source_id"]
        row["split"] = split(row["work_group"])


def tcp(cache, out):
    rows, skipped = [], Counter()
    for path in sorted(cache.glob("*.xml")):
        tree = ET.parse(path)
        body = tree.find(".//{*}text/{*}body")
        if body is None:
            skipped["no_body"] += 1
            continue
        # Collect explicit tune directions in the printed text, independently
        # of the catalogue title. Reject conflicting directions or long books.
        before, later, lines, started = {}, set(), [], False
        for e in body.iter():
            tag = e.tag.split("}")[-1]
            if tag == "l":
                started = True
                if flat(e):
                    lines.append(flat(e))
            if tag in {"head", "opener", "byline", "argument", "p"}:
                name = tune(e)
                if name:
                    key = " ".join(words(name))
                    if started:
                        later.add(key)
                    else:
                        before[key] = name
        if len(before) != 1 or later - before.keys() or not 12 <= len(lines) <= 350:
            skipped["no_unambiguous_preverse_cue_or_outside_length"] += 1
            continue
        key, name = next(iter(before.items()))
        safe = remove_answer(lines, name)
        if len(safe) < 12:
            skipped["too_few_clean_lines"] += 1
            continue
        rows.append(dict(source_id=path.stem, target=name, target_key=key,
                         text="\n".join(safe), cue_removed_lines=len(lines)-len(safe)))
    group_works(rows)
    group_keys = {(r["work_group"],r["target_key"]) for r in rows}
    documented = Counter(t for _,t in group_keys)
    with gzip.open(out / "english-printed-tunes.jsonl.gz", "wt", encoding="utf-8") as file:
        for row in rows:
            dump(file,row)
    return dict(scanned=len(rows)+sum(skipped.values()), kept=len(rows), skipped=dict(skipped),
                groups=len({r["work_group"] for r in rows}), literal_tunes=len(documented),
                literal_tunes_in_multiple_groups=sum(n >= 2 for n in documented.values()),
                work_groups_by_split=dict(Counter(split(k) for k in {r["work_group"] for r in rows})),
                rows_by_split=dict(Counter(r["split"] for r in rows)))


def dutch(source, out):
    counters, families, seen = Counter(), Counter(), set()
    with gzip.open(source, "rt") as records, gzip.open(out / "dutch-song-families.jsonl.gz", "wt", encoding="utf-8") as file:
        for line in records:
            row = json.loads(line)
            counters["scanned"] += 1
            feat = row["features"]
            if not feat.get("lyrics"):
                continue
            counters["with_lyrics"] += 1
            if not row.get("tunefamily") or not row.get("tunefamily_full"):
                continue
            counters["with_lyrics_and_family"] += 1
            lyric_words, chunk = [], ""
            for syllable, ends in zip(feat["lyrics"], feat["wordend"], strict=True):
                if syllable:
                    chunk += str(syllable).strip("-_~ ")
                if ends and chunk:
                    lyric_words.append(chunk)
                    chunk = ""
            if chunk:
                lyric_words.append(chunk)
            text = " ".join(lyric_words)
            tokens = words(text)
            if len(tokens) < 12:
                continue
            key = (" ".join(tokens), row["tunefamily"])
            if key in seen:
                continue
            seen.add(key)
            families[row["tunefamily"]] += 1
            counters["kept_unique_text_family"] += 1
            # Auxiliary pretraining only. The English test is a separate corpus.
            dump(file,dict(source_id=row["id"], text=text, target_family=row["tunefamily"],
                           family_name=row["tunefamily_full"], split="auxiliary"))
    return dict(counters, families=len(families), families_with_multiple_texts=sum(v>1 for v in families.values()))


KEY = {
    "assertiveness": (1,-6,-21,26,-31), "activity": (11,16),
    "altruism": (7,22,-27,32), "compliance": (-2,-12,17), "order": (-8,-18),
    "self_discipline": (13,-23,28,38,-43), "anxiety": (-9,19,-34,39),
    "depression": (4,29), "aesthetics": (30,-41,44), "ideas": (10,15,25,-35,40),
}
ACQUIESCENCE = (1,21,6,16,31,36,2,17,7,12,27,42,32,37,3,43,8,13,18,33,23,28,9,19,24,29,34,39,5,35,30,41)


def twin(source, out):
    counts, ids = Counter(), set()
    contexts = {"ideal":"QID268_TEXT","ought":"QID269_TEXT","actual":"QID270_TEXT"}
    with source.open(encoding="utf-8-sig", newline="") as src, gzip.open(out / "twin-masked-contexts.jsonl.gz","wt",encoding="utf-8") as file:
        for raw in csv.DictReader(src):
            pid = raw["pid"]
            assert pid not in ids
            ids.add(pid)
            key = hashlib.sha256(("Twin-2K-500:" + pid).encode()).hexdigest()[:20]
            partition = split(key)
            answers = {i:int(raw[f"QID25_{i}"]) for i in range(1,45)}
            assert all(v in range(1,6) for v in answers.values())
            center = statistics.mean(answers[i] for i in ACQUIESCENCE)
            targets = {f:round(statistics.mean((answers[abs(i)]-center)*(1 if i>0 else -1) for i in items),5)
                       for f,items in KEY.items()}
            for size in (1,2,3):
                for keys in itertools.combinations(contexts,size):
                    texts = {k:raw[contexts[k]].strip() for k in keys}
                    assert all(texts.values())
                    dump(file,dict(participant_group=key,split=partition, texts=texts, target=targets))
                    counts[partition] += 1
    return dict(people=len(ids), masks=sum(counts.values()), rows_by_split=dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tcp_cache",type=Path)
    parser.add_argument("dutch_features",type=Path)
    parser.add_argument("twin_csv",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    summary = {"tcp":tcp(args.tcp_cache,args.out), "dutch":dutch(args.dutch_features,args.out),
               "twin":twin(args.twin_csv,args.out)}
    (args.out/"counts.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
