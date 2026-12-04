"""Audit real repeat outcomes in the public HEXACO-100 data without scoring blind rows."""

import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from adapter_identity_audit import grouped_histograms, histogram, predict, shuffle_within_key, summary
from adapter_identity_lora import evaluate, frozen_projection, response_prompts, scores
from adapter_identity_qwen_probe import feature_digest


XML = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REVERSE = [6, 54, 12, 36, 84, 42, 66, 90, 72, 96, 29, 77, 35, 59, 41, 89,
           95, 52, 76, 10, 82, 16, 70, 94, 51, 75, 9, 15, 63, 87, 21, 93,
           50, 74, 56, 80, 38, 20, 44, 92, 1, 25, 55, 79, 13, 85, 19, 91, 99, 100]


def read_sheet(archive, sheet, selected, columns):
    # Worksheet row positions align across waves in the authors' export. Read
    # the header and selected data cells only. There are no participant IDs.
    strings = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
    data = {}
    observed_rows = set()
    with archive.open(f"xl/worksheets/sheet{sheet}.xml") as stream:
        for _, row in ET.iterparse(stream, events=["end"]):
            if row.tag != f"{{{XML['s']}}}row":
                continue
            number = int(row.attrib["r"])
            observed_rows.add(number)
            if number == 1 or number in selected:
                cells = row.findall("s:c", XML)
                if len(cells) != columns:
                    raise ValueError(f"Unexpected number of columns in sheet {sheet}")
                values = [cell.find("s:v", XML).text for cell in cells]
                data[number] = [strings[int(v)] for v in values] if number == 1 else [float(v) for v in values]
            row.clear()
    if observed_rows != set(range(1, 418)):
        raise ValueError(f"Unexpected schema in sheet {sheet}")
    return data.pop(1), np.array([data[i] for i in selected])


def load_wave_data(workbook, properties, *, blind=False):
    order = np.random.default_rng(20261204).permutation(np.arange(2, 418))
    evaluation = order[312:] if blind else order[208:312]
    observed = np.concatenate((order[:208], evaluation)).tolist()
    with ZipFile(workbook) as archive:
        keys, t1 = read_sheet(archive, 5, observed, 100)
        t2_keys, t2 = read_sheet(archive, 6, observed, 100)
        facet_keys, facets = read_sheet(archive, 3, observed[:208], 25)
    if keys != t2_keys or len(set(keys)) != 100:
        raise ValueError("Item columns do not align across waves")
    with properties.open(encoding="utf-8-sig", newline="") as stream:
        item_rows = {row["itemCode2"]: row for row in csv.DictReader(stream)}
    if set(keys) != set(item_rows):
        raise ValueError("Question descriptions and workbook headers differ")
    is_reverse = np.isin(np.arange(1, 101), REVERSE)
    # The author export holds keyed scores, verified against the facet sheets
    # on training rows. Restore the original responses before prompting.
    for i, facet in enumerate(facet_keys):
        columns = np.array([key.split(".")[0] == facet for key in keys])
        if not np.allclose(t1[:208, columns].mean(axis=1), facets[:, i]):
            raise ValueError(f"Keyed orientation does not reproduce authors' facet {facet}")
    for wave in (t1, t2):
        if not np.isin(wave, [1, 2, 3, 4, 5]).all():
            raise ValueError("Observed responses outside 1–5")
        wave[:, is_reverse] = 6 - wave[:, is_reverse]
    domains = np.array(["L" if key.startswith("LT.") else item_rows[key]["itemCode"][0] for key in keys])
    target = np.flatnonzero(np.isin(domains, list("CH")))
    sources = []
    for blocks in ("EA", "XO"):
        columns = np.flatnonzero(np.isin(domains, list(blocks)))
        groups = [np.flatnonzero((domains[columns] == domain) & (is_reverse[columns] == rev))
                  for domain in blocks for rev in (False, True)]
        sources.append((columns, groups))
    if len(target) != 32 or [len(columns) for columns, _ in sources] != [32, 32]:
        raise ValueError("Unexpected split of HEXACO domains")
    statements = [item_rows[key]["Item"] for key in keys]
    return t1.astype(int), t2.astype(int), sources, target, statements


def reference_results(t1, t2, sources, target):
    train, dev = t1[:208], t1[208:]
    target_train, actual = t2[:208, target], t2[208:, target]
    style = np.hstack([histogram(dev[:, s]) for s, _ in sources])
    left, right = np.split(np.random.default_rng(8149).permutation(len(dev)), 2)
    i, j = linear_sum_assignment(cdist(style[left], style[right], metric="cityblock"))
    u, v = left[i], right[j]
    draws = np.random.default_rng(42).integers(len(u), size=(10000, len(u)))
    raw, control, binned = [], [], []
    rng = np.random.default_rng(1974)
    for source, groups in sources:
        known, fitted = dev[:, source], train[:, source]
        fit = predict(fitted, known, target_train)
        shuffled = np.mean([predict(shuffle_within_key(fitted, groups, rng), shuffle_within_key(known, groups, rng), target_train)
                            for _ in range(32)], axis=0)
        hist = predict(grouped_histograms(fitted, groups), grouped_histograms(known, groups), target_train)
        raw.append(scores(fit, actual, u, v))
        control.append(scores(shuffled, actual, u, v))
        binned.append(scores(hist, actual, u, v))
    serial = {}
    for method, values in (("ridge", raw), ("shuffle_ridge", control), ("histogram_ridge", binned),
                           ("increment_over_shuffle", np.subtract(raw, control))):
        serial[method] = {"raw": summary(np.asarray(values)[:, 0].T, draws),
                          "centered": summary(np.asarray(values)[:, 1].T, draws)}
    same_questions = scores(dev[:, target], actual, u, v)
    serial["same_questions_wave1_reference"] = {
        label: summary(values[:, None].repeat(2, axis=1), draws)["mean"]
        for label, values in zip(("raw", "centered"), same_questions, strict=True)
    }
    serial["paired_people"] = len(u)
    return serial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("properties", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    t1, t2, sources, target, statements = load_wave_data(args.workbook, args.properties)
    report = {"partition_sizes": {"train": 208, "validation": 104, "blind": 104},
              "reference": reference_results(t1, t2, sources, target),
              "sources_sha256": {"workbook": feature_digest(args.workbook), "properties": feature_digest(args.properties)}}
    if args.model:
        report["lora"] = evaluate(t1[:208], t1[208:], *frozen_projection(args.model, response_prompts(statements)),
                                  sources=sources, target=target, train_outcomes=t2[:208], dev_outcomes=t2[208:],
                                  conditional=args.conditional)
        report["sources_sha256"]["model"] = feature_digest(args.model / "model.safetensors")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
