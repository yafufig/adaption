"""An in-context baseline on every held-out 100NP person, with exact prefix reuse."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapter_identity_100np import load_cohort
from adapter_identity_audit import histogram, predict, summary
from adapter_identity_lora import scores
from adapter_identity_qwen_probe import feature_digest


PREFIX = "Predict how the same respondent would rate a new personality statement. Their earlier ratings are shown below.\n"
SUFFIX = "New statement: {statement}\nGive one rating from 1 (disagree) to 5 (agree), using the scale demonstrated above.\nAnswer: "


def contexts(statements, answers):
    return [PREFIX + "\n".join(f"{q} = {r}" for q, r in zip(statements, row, strict=True)) + "\n\n" for row in answers]


@torch.inference_mode()
def forecasts(model, tokenizer, source_contexts, questions):
    tokenizer.padding_side = "right"
    suffixes = [SUFFIX.format(statement=q) for q in questions]
    tail = tokenizer(suffixes, padding=True, add_special_tokens=False, return_tensors="pt")
    suffix_lengths = tail.attention_mask.sum(dim=1) - 1
    labels = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    if any(len(label) != 1 for label in labels):
        raise ValueError("Choice labels must be represented by one token")
    output_weights = model.lm_head.weight[[x[0] for x in labels]]
    expected_scale = torch.arange(1, 6).float()
    choice_count = len(suffixes)
    for prefix in source_contexts[:2]:
        head_ids = tokenizer.encode(prefix, add_special_tokens=False)
        for suffix in suffixes:
            suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
            if head_ids + suffix_ids != tokenizer.encode(prefix + suffix, add_special_tokens=False):
                raise ValueError("The tokenizer changed tokens at the cache boundary")
    estimates = []
    for start in range(0, len(source_contexts), 10):
        head = tokenizer(source_contexts[start:start + 10], padding=True, add_special_tokens=False, return_tensors="pt")
        masks = head.attention_mask
        size = len(masks)
        cached = model.model(**head, use_cache=True).past_key_values
        cached.batch_repeat_interleave(choice_count)
        tail_ids = tail.input_ids.repeat(size, 1)
        suffix_mask = tail.attention_mask.repeat(size, 1)
        attention = torch.cat((masks.repeat_interleave(choice_count, dim=0), suffix_mask), dim=1)
        position_ids = masks.sum(dim=1).repeat_interleave(choice_count)[:, None] + torch.arange(tail_ids.shape[1])
        hidden = model.model(input_ids=tail_ids, attention_mask=attention, position_ids=position_ids,
                             past_key_values=cached, use_cache=False).last_hidden_state
        logits = F.linear(hidden[torch.arange(size * choice_count), suffix_lengths.repeat(size)], output_weights)
        estimates.append((logits.float().softmax(-1) @ expected_scale).reshape(size, choice_count).numpy())
        if start == 0:
            direct = tokenizer([source_contexts[0] + suffixes[0]], add_special_tokens=False, return_tensors="pt")
            raw = model.model(**direct, use_cache=False).last_hidden_state[0, -1]
            torch.testing.assert_close(F.linear(raw, output_weights), logits[0], atol=0.005, rtol=0.001)
    return np.concatenate(estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    train, test, y_train, y_test, histories, target, items, info = load_cohort(args.archive)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).float().eval()
    style = np.hstack([histogram(test[:, source]) for source, _ in histories])
    left, right = np.array_split(np.random.default_rng(8149).permutation(len(test)), 2)
    i, j = linear_sum_assignment(cdist(style[left], style[right], metric="cityblock"))
    u, v = left[i], right[j]
    people_draws = np.random.default_rng(43).integers(len(test), size=(10000, len(test)))
    pair_draws = np.random.default_rng(42).integers(len(u), size=(10000, len(u)))
    results, errors, mse = [], [], []
    for source, _ in histories:
        prompts = contexts([items[i] for i in source], test[:, source])
        wave2 = y_test[:, target]
        pred = forecasts(model, tokenizer, prompts, [items[i] for i in target])
        ridge = predict(train[:, source], test[:, source], y_train[:, target])
        results.append(scores(pred, wave2, u, v)[1])
        error = np.square(pred - wave2)
        errors.append((error - np.square(ridge - wave2)).mean(axis=1))
        mse.append(float(error.mean()))
    data = {"cohort": info, "pairs": len(u), "model_weights_sha256": feature_digest(args.model / "model.safetensors"),
            "archive_sha256": feature_digest(args.archive), "mse_by_history": mse,
            "centered_pairing": summary(np.column_stack(results), pair_draws),
            "error_minus_ridge": summary(np.column_stack(errors), people_draws)}
    with args.output.open("x") as output:
        output.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
