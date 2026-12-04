"""R1: how much item-response pairing a ridge rival extracts, and a paired comparison with the frozen LoRA.

Protocol: adapter-identity-ridge-reference.md (v1.0). Writes aggregates only; per-pair values and
forecasts go to a separate local file that must stay out of the repository.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import adapter_identity_lora as experiment
from adapter_identity_audit import (
    DOMAINS, SOURCE_DOMAINS, TARGET_DOMAIN, histogram, history_columns, load_twin_partition, predict,
    shuffle_within_key, summary,
)
from adapter_identity_qwen_probe import feature_digest

SHUFFLES = experiment.SHUFFLES
ORDER = ("pooled", "personal", "shuffled", "ridge", "histogram_ridge", "increment")


def pairs_and_draws(dev, sources):
    # Same matching and bootstrap draws as adapter_identity_lora.evaluate.
    style = np.hstack([histogram(dev[:, s]) for s, _ in sources])
    left, right = np.array_split(np.random.default_rng(8149).permutation(len(dev)), 2)
    i, j = linear_sum_assignment(cdist(style[left], style[right], metric="cityblock"))
    u, v = left[i], right[j]
    draws = np.random.default_rng(42).integers(len(u), size=(10000, len(u)))
    return u, v, draws


def centered(predictions, truth, u, v):
    return experiment.scores(predictions, truth, u, v)[1]


def ridge_reference(train, dev, *, sources=None, target=None, train_outcomes=None, dev_outcomes=None):
    if sources is None:
        sources = [history_columns(d) for d in SOURCE_DOMAINS]
    if target is None:
        target = np.abs(DOMAINS[TARGET_DOMAIN]) - 1
    train_outcomes = train if train_outcomes is None else train_outcomes
    dev_outcomes = dev if dev_outcomes is None else dev_outcomes
    u, v, draws = pairs_and_draws(dev, sources)
    truth = dev_outcomes[:, target]
    y = train_outcomes[:, target]
    rng = np.random.default_rng(1974)       # replays the LoRA shuffles
    world = np.random.default_rng(31337)    # independent stream for R1b
    real, r1a_shuffled, r1b_shuffled, per_source = [], [], [], []
    for source, groups in sources:
        known = dev[:, source]
        shuffled_histories = [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]
        fit = train[:, source]
        real_forecast = predict(fit, known, y)
        a = np.mean([predict(fit, h, y) for h in shuffled_histories], axis=0)
        b = np.mean([predict(shuffle_within_key(fit, groups, world), shuffle_within_key(known, groups, world), y)
                     for _ in range(SHUFFLES)], axis=0)
        real.append(centered(real_forecast, truth, u, v))
        r1a_shuffled.append(centered(a, truth, u, v))
        r1b_shuffled.append(centered(b, truth, u, v))
        per_source.append({"ridge": real_forecast, "ridge_input_shuffled": a, "ridge_world_shuffled": b})
    real, r1a_shuffled, r1b_shuffled = (np.column_stack(x) for x in (real, r1a_shuffled, r1b_shuffled))
    result = {
        "pairs": len(u),
        "ridge_centered": summary(real, draws),
        "r1a_ridge_input_shuffled_centered": summary(r1a_shuffled, draws),
        "r1a_increment": summary(real - r1a_shuffled, draws),
        "r1b_ridge_world_shuffled_centered": summary(r1b_shuffled, draws),
        "r1b_increment": summary(real - r1b_shuffled, draws),
    }
    local = {"u": u, "v": v, "ridge_real": real, "r1a": real - r1a_shuffled, "r1b": real - r1b_shuffled,
             "forecasts": per_source, "truth": truth}
    return result, local, draws


def lora_per_pair(train, dev, model_path, prompts, **kwargs):
    captured_summaries, captured_forecasts = [], []
    original_scores = experiment.scores

    def keep_summary(values, draws):
        captured_summaries.append(np.array(values))
        return summary(values, draws)

    def keep_scores(predictions, truth, u, v):
        captured_forecasts.append(np.array(predictions))
        return original_scores(predictions, truth, u, v)

    with patch.object(experiment, "summary", keep_summary), patch.object(experiment, "scores", keep_scores):
        run = experiment.evaluate(train, dev, *experiment.frozen_projection(model_path, prompts), **kwargs)
    values = {}
    for k, name in enumerate(ORDER):
        values[name] = {"raw": captured_summaries[2 * k], "centered": captured_summaries[2 * k + 1]}
    forecasts = [dict(zip(ORDER[:5], captured_forecasts[5 * s:5 * s + 5])) for s in range(len(captured_forecasts) // 5)]
    return run, values, forecasts


def compare(name, data, args, model_path, prompts, published, **kwargs):
    train, dev = data
    reference, local, draws = ridge_reference(train, dev, **kwargs)
    out = {"ridge_reference": reference}
    if model_path is not None:
        run, values, forecasts = lora_per_pair(train, dev, model_path, prompts, **kwargs)
        lora_increment = values["increment"]["centered"]
        reproduced = float(lora_increment.mean())
        ridge_check = float(np.max(np.abs(values["ridge"]["centered"] - local["ridge_real"])))
        out["lora_reproduction"] = {"published_centered_increment": published,
                                    "reproduced_centered_increment": reproduced,
                                    "absolute_difference": abs(reproduced - published),
                                    "within_1e-3": abs(reproduced - published) <= 1e-3,
                                    "max_abs_ridge_mismatch_vs_frozen_code": ridge_check}
        out["lora_centered_increment"] = summary(lora_increment, draws)
        out["r1c_ridge_r1a_minus_lora_increment"] = summary(local["r1a"] - lora_increment, draws)
        out["r1c_ridge_r1b_minus_lora_increment"] = summary(local["r1b"] - lora_increment, draws)
        out["mse_by_history"] = run["mse_by_history"]
        local["lora"] = {key: {m: values[key][m] for m in ("raw", "centered")} for key in values}
        local["lora_forecasts"] = forecasts
    np.save(args.local / f"r1-{name}.npy", np.array(local, dtype=object), allow_pickle=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="work/adapter-evidence")
    parser.add_argument("twin", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("local", type=Path, help="local-only directory for per-pair values")
    parser.add_argument("--skip-lora", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.local.mkdir(parents=True, exist_ok=True)
    root = args.root
    qwen = None if args.skip_lora else root / "qwen3-0.6b"
    blind = json.loads((Path(__file__).parent / "adapter-identity-blind.json").read_text())
    ipip1 = json.loads((Path(__file__).parent / "adapter-identity-ipip-test.json").read_text())
    ipip2 = json.loads((Path(__file__).parent / "adapter-identity-ipip-fresh-qwen3.json").read_text())
    np100 = json.loads((Path(__file__).parent / "adapter-identity-100np-test.json").read_text())
    result = {"protocol": "adapter-identity-ridge-reference.md v1.0", "status": "re-analysis of previously opened test data"}

    from adapter_identity_hexaco import load_wave_data
    from adapter_identity_ipip import load_ipip
    from adapter_identity_100np import load_cohort

    twin_train, twin_test = load_twin_partition(args.twin, "test")[0]
    result["twin"] = compare("twin", (twin_train, twin_test), args, None, None, None)
    t1, t2, sources, target, _ = load_wave_data(root / "hexaco100-retest.xlsx", root / "hexaco100-properties.csv", blind=True)
    result["hexaco"] = compare("hexaco", (t1[:208], t1[208:]), args, None, None, None, sources=sources, target=target,
                               train_outcomes=t2[:208], dev_outcomes=t2[208:])
    for name, offset, published in (("ipip1", 0, ipip1["models"]["qwen3-0.6b"]["increment"]["centered"]["mean"]),
                                    ("ipip2", 3600, ipip2["ipip"]["frozen_metrics"]["increment"]["centered"]["mean"])):
        train, test, items, sources, _, _ = load_ipip(root / "ipip50.zip", offset=offset)
        result[name] = compare(name, (train, test), args, qwen, experiment.response_prompts(items), published,
                               sources=sources, target=np.arange(20, 30))
    train, test, t2_train, t2_test, sources, target, items, _ = load_cohort(root / "100np.RData")
    result["100np"] = compare("100np", (train, test), args, qwen, experiment.response_prompts(items),
                              np100["models"]["qwen3-0.6b"]["increment"]["centered"]["mean"],
                              sources=sources, target=target, train_outcomes=t2_train, dev_outcomes=t2_test)
    result["inputs_sha256"] = {"ipip": feature_digest(root / "ipip50.zip"), "100np": feature_digest(root / "100np.RData")}
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
