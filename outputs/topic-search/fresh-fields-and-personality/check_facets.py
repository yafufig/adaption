"""Reanalyse Sample 2 in SripadaLab/personality_llm_zero_shot.

Run with the path to a checkout of the public repository. Requires numpy.
Prints aggregate cross-validated errors only. No model calls are made.
"""

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np


DOMAINS = ["Neuroticism", "Extraversion", "Openness", "Agreeableness", "Conscientiousness"]
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def human_responses(path):
    with zipfile.ZipFile(path) as workbook:
        strings = ["".join(el.itertext()) for el in ET.fromstring(workbook.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(workbook.read("xl/worksheets/sheet2.xml"))
    rows = sheet.find(XML + "sheetData")

    def values(row):
        parsed = {}
        for cell in row:
            column = re.sub(r"[0-9]", "", cell.get("r"))
            value = cell.findtext(XML + "v", "")
            parsed[column] = strings[int(value)] if cell.get("t") == "s" else value
        return parsed

    headers = values(rows[0])
    assert "neo120" in headers.values()
    records = [{headers[k]: v for k, v in values(row).items() if k in headers} for row in rows[1:]]
    return {r["participantID"]: r for r in records}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {r["participantID"]: r for r in csv.DictReader(file)}


def loo_error(predictors, outcomes):
    design = np.column_stack([np.ones(len(outcomes)), predictors])
    inverse = np.linalg.pinv(design)
    residual = outcomes - design @ (inverse @ outcomes)
    leverage = np.einsum("ij,ji->i", design, inverse)
    return residual / (1 - leverage)


def audit_conscientiousness(human, model_domains):
    rows = []
    for pid, row in human.items():
        ids = range(5, 121, 5)
        if any(row[f"neo{i}"] in {"NA", ""} for i in ids):
            continue
        keyed = [float(row.get(f"neo{i}_R", row[f"neo{i}"])) for i in ids]
        facets = np.reshape(keyed, (4, 6)).mean(axis=0)
        equal_weight = facets.mean()
        alternative = (facets.sum() + facets[4] - facets[5]) / 6
        rows.append((equal_weight, alternative, float(row["neoConscientiousness"]),
                     float(model_domains[pid]["neoConscientiousness"])))
    standard, alternative, published, predicted = np.array(rows).T
    return {
        "subjects_with_complete_domain_items": len(rows),
        "published_differs_from_standard": int((~np.isclose(standard, published)).sum()),
        "published_matches_double_C5_omit_C6": int(np.isclose(alternative, published).sum()),
        "pearson_published_with_model": float(np.corrcoef(published, predicted)[0, 1]),
        "pearson_standard_with_model": float(np.corrcoef(standard, predicted)[0, 1]),
    }


def analyse(human_path, model_items_path, model_domains_path):
    human = human_responses(human_path)
    model_items = read_csv(model_items_path)
    model_domains = read_csv(model_domains_path)
    assert human.keys() == model_items.keys() == model_domains.keys()
    h_rows, m_rows = [], []
    domain_disagreements = np.zeros(5, dtype=int)
    for participant, record in human.items():
        # Published human spreadsheet supplies an explicitly reverse-keyed
        # column for every negative item. The model CSV is already keyed.
        if any(record.get(f"neo{i}", "") in {"NA", ""} for i in range(1, 121)):
            continue
        h_values = [record.get(f"neo{i}_R", record[f"neo{i}"]) for i in range(1, 121)]
        if any(v in {"NA", ""} for v in h_values):
            continue
        h = np.array(h_values, dtype=float).reshape(4, 6, 5)
        m = np.array([model_items[participant][f"question_{i}"] for i in range(1, 121)], dtype=float).reshape(4, 6, 5)
        # Four 30-item cycles. Within each, the five domains alternate six times.
        published_model = [float(model_domains[participant]["neo" + d]) for d in DOMAINS]
        published_human = [float(record["neo" + d]) for d in DOMAINS]
        np.testing.assert_allclose(m.mean(axis=(0, 1)), published_model, atol=0.00001)
        domain_disagreements += ~np.isclose(h.mean(axis=(0, 1)), published_human, atol=0.00001)
        h_rows.append(h.mean(axis=0))
        m_rows.append(m.mean(axis=0))
    actual, estimated = np.array(h_rows), np.array(m_rows)
    broad = estimated.mean(axis=1)
    base_errors, full_errors = [], []
    for f in range(6):
        for d in range(5):
            truth = actual[:, f, d]
            base_errors.append(loo_error(broad, truth))
            predictors = np.column_stack([broad, estimated[:, f, d]])
            full_errors.append(loo_error(predictors, truth))
    base_mse = (np.array(base_errors) ** 2).mean(axis=1)
    full_mse = (np.array(full_errors) ** 2).mean(axis=1)
    agreeing = np.tile(domain_disagreements == 0, 6)
    return {
        "participants_available": len(human),
        "participants_complete": len(actual),
        "facets": len(base_mse),
        "broad_only_mse": float(base_mse.mean()),
        "broad_and_facet_mse": float(full_mse.mean()),
        "relative_mse_reduction_percent": float(100 * (1 - full_mse.mean() / base_mse.mean())),
        "facets_with_lower_mse": int((full_mse < base_mse).sum()),
        "subject_counts_by_domain_with_scoring_disagreement": dict(zip(DOMAINS, domain_disagreements.tolist())),
        "sensitivity_facets_from_agreeing_domains": int(agreeing.sum()),
        "sensitivity_relative_reduction_percent": float(100 * (1 - full_mse[agreeing].mean() / base_mse[agreeing].mean())),
        "conscientiousness_scoring_audit": audit_conscientiousness(human, model_domains),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    root = parser.parse_args().repo / "supplementary_data"
    model = root / "LLM Scored Traits Output" / "Sample 2"
    result = analyse(
        root / "Self-Reported Data" / "Sample 2 Self Report.xlsx",
        model / "per_question_responses" / "aapecs_llms_avg_text_per_question_responses_int.csv",
        model / "per_trait_scores" / "aapecs_llms_avg_text_per_question_scores.csv",
    )
    print(json.dumps(result, indent=2))
