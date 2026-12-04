"""Development experiment with LoRA on a pretrained transformer's last MLP projection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapter_identity_audit import (
    DOMAINS, SOURCE_DOMAINS, TARGET_DOMAIN, grouped_histograms, histogram,
    history_columns, load_closed_excluded, predict, shuffle_within_key, summary,
)
from adapter_identity_qwen_probe import feature_digest
from brockbank2025_audit import SCALE_SOURCE, read_csv, read_pinned_archive


RANK = 4
SHUFFLES = 8
STEPS = 35
SCALE_PROMPT = "Choose 1 (strongly disagree), 2 (disagree), 3 (neutral), 4 (agree), or 5 (strongly agree)."


def response_prompts(statements):
    return [f"{SCALE_PROMPT}\nStatement: {' '.join(statement.split())}\nAnswer: " for statement in statements]


def item_prompts(archive):
    rows = read_csv(read_pinned_archive(archive, (SCALE_SOURCE,))[SCALE_SOURCE])
    items = {int(row["scale_id"]): row["scale_text"] for row in rows if row["scale_id"].isdigit()}
    return response_prompts(items[i] for i in range(20, 64))


def frozen_projection(model_path, prompts):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True).float().eval()
    model.requires_grad_(False)
    choices = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    if any(len(ids) != 1 for ids in choices) or len({ids[0] for ids in choices}) != 5:
        raise ValueError(f"Each choice needs a distinct token: {choices}")
    choices = [ids[0] for ids in choices]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt")
    positions = torch.arange(inputs.input_ids.shape[1]).expand_as(inputs.input_ids)
    last = positions.masked_fill(inputs.attention_mask == 0, -1).max(dim=1).values
    index = (torch.arange(len(prompts)), last)
    frozen = {}
    layer = model.model.layers[-1]

    def cache_projection(_, arguments, output):
        frozen["projection_input"] = arguments[0][index]

    def cache_hidden(_, arguments):
        frozen["hidden"] = arguments[0][index]

    hooks = [layer.mlp.down_proj.register_forward_hook(cache_projection),
             model.model.norm.register_forward_pre_hook(cache_hidden)]
    with torch.no_grad():
        expected = model(**inputs, use_cache=False).logits[index][:, choices]
    for hook in hooks:
        hook.remove()
    norm = model.model.norm
    weights = model.lm_head.weight[choices].detach()

    def choice_logits(hidden):
        return F.linear(norm(hidden), weights)

    torch.testing.assert_close(choice_logits(frozen["hidden"]), expected, atol=1e-5, rtol=1e-5)
    with torch.random.fork_rng():
        torch.manual_seed(50)
        a = torch.randn(RANK, layer.mlp.down_proj.in_features) * 0.02
        b = torch.randn(layer.mlp.down_proj.out_features, RANK) * 0.02
    hook = layer.mlp.down_proj.register_forward_hook(lambda _, args, out: out + F.linear(F.linear(args[0], a), b))
    with torch.no_grad():
        expected = model(**inputs, use_cache=False).logits[index][:, choices]
    hook.remove()
    actual = choice_logits(frozen["hidden"] + F.linear(F.linear(frozen["projection_input"], a), b))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    return frozen["projection_input"], frozen["hidden"], choice_logits


def assignment_loss(logits, labels, item_pairs):
    left, right = item_pairs.T
    u, v = labels[:, left], labels[:, right]
    logits_left, logits_right = logits[:, left], logits[:, right]
    actual = logits_left.gather(-1, u[..., None]) + logits_right.gather(-1, v[..., None])
    swapped = logits_left.gather(-1, v[..., None]) + logits_right.gather(-1, u[..., None])
    evidence = (actual - swapped).squeeze(-1)
    unequal = u != v
    return (F.softplus(-evidence) * unequal).sum(-1) / unequal.sum(-1).clamp_min(1)


def fit_lora(features, base, targets, choice_logits, steps, seed, item_pairs=None):
    count = len(targets)
    generator = torch.Generator().manual_seed(seed)
    start = torch.randn(1, features.shape[-1], RANK, generator=generator) / np.sqrt(features.shape[-1])
    a = nn.Parameter(start.expand(count, -1, -1).clone())
    b = nn.Parameter(torch.zeros(count, RANK, base.shape[-1]))
    optimizer = torch.optim.AdamW((a, b), lr=0.005)

    def loss_for(hidden):
        logits = choice_logits(hidden)
        if item_pairs is not None:
            return assignment_loss(logits, targets, item_pairs)
        return -(targets * logits.log_softmax(-1)).sum(-1).mean(-1)

    initial = loss_for(base.expand(count, -1, -1)).detach()
    for _ in range(steps):
        optimizer.zero_grad()
        loss_for(base + (features @ a) @ b).sum().backward()
        optimizer.step()
    trained = loss_for(base + (features @ a) @ b).detach()
    if not torch.isfinite(trained).all():
        raise ValueError("LoRA optimization returned a nonfinite loss")
    return a.detach(), b.detach(), float(initial.mean()), float(trained.mean())


def scores(predictions, truth, u, v):
    centered_pred = predictions - predictions.mean(axis=-1, keepdims=True)
    centered_truth = truth - truth.mean(axis=-1, keepdims=True)
    raw = ((predictions[u] - predictions[v]) * (truth[u] - truth[v])).mean(axis=-1)
    adjusted = ((centered_pred[u] - centered_pred[v]) * (centered_truth[u] - centered_truth[v])).mean(axis=-1)
    return [raw, adjusted]


def evaluate(train, dev, projection, hidden, choice_logits, *,
             sources=None, target=None, train_outcomes=None, dev_outcomes=None, conditional=False):
    if sources is None:
        sources = [history_columns(d) for d in SOURCE_DOMAINS]
    if target is None:
        target = np.abs(DOMAINS[TARGET_DOMAIN]) - 1
    train_outcomes = train if train_outcomes is None else train_outcomes
    dev_outcomes = dev if dev_outcomes is None else dev_outcomes
    style = np.hstack([histogram(dev[:, s]) for s, _ in sources])
    left, right = np.array_split(np.random.default_rng(8149).permutation(len(dev)), 2)
    i, j = linear_sum_assignment(cdist(style[left], style[right], metric="cityblock"))
    u, v = left[i], right[j]
    draws = np.random.default_rng(42).integers(len(u), size=(10000, len(u)))
    rng = np.random.default_rng(1974)
    label_values = torch.arange(1, 6, dtype=torch.float32)
    train_distributions = F.one_hot(torch.as_tensor(train - 1), 5).float().mean(dim=0, keepdim=True)
    a, b, init, final = fit_lora(projection, hidden, train_distributions, choice_logits, 60, 773)
    global_hidden = (hidden + (projection @ a[0]) @ b[0]).detach()
    pooled_pred = (choice_logits(global_hidden[target]).softmax(-1) @ label_values).numpy()
    truth = dev_outcomes[:, target]
    metrics = {name: [] for name in ("pooled", "personal", "shuffled", "ridge", "histogram_ridge", "increment")}
    losses = []
    mse = []
    for source, groups in sources:
        known = dev[:, source]
        histories = np.stack([known] + [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)])
        labels = torch.as_tensor(histories.reshape(-1, len(source)) - 1)
        pairs = None
        if conditional:
            pairs = torch.cat([torch.combinations(torch.as_tensor(group), r=2) for group in groups])
            # A different label offset per domain and sign must leave the loss invariant.
            logits = choice_logits(global_hidden[source])
            offset = torch.zeros_like(logits)
            for index, group in enumerate(groups, 1):
                offset[group] = torch.arange(5).square() * (0.03 * index)
            sample = labels[:64]
            torch.testing.assert_close(assignment_loss(logits.expand(len(sample), -1, -1), sample, pairs),
                                       assignment_loss((logits + offset).expand(len(sample), -1, -1), sample, pairs))
        distributions = labels if conditional else F.one_hot(labels, 5).float()
        pred, observed_losses = [], []
        for batch in distributions.split(64):
            a, b, loss_initial, loss_final = fit_lora(projection[source], global_hidden[source], batch,
                                                      choice_logits, STEPS, 862, pairs)
            logits = choice_logits(global_hidden[target] + (projection[target] @ a) @ b)
            pred.append((logits.softmax(-1) @ label_values).numpy())
            observed_losses.append((loss_initial, loss_final, len(batch)))
        pred = np.concatenate(pred).reshape(SHUFFLES + 1, len(dev), len(target))
        raw_pred = pred[0]
        shuffled_pred = pred[1:].mean(axis=0)
        fit_answers = train[:, source]
        forecasts = {
            "pooled": np.broadcast_to(pooled_pred, truth.shape), "personal": raw_pred,
            "shuffled": shuffled_pred, "ridge": predict(fit_answers, known, train_outcomes[:, target]),
            "histogram_ridge": predict(grouped_histograms(fit_answers, groups), grouped_histograms(known, groups), train_outcomes[:, target]),
        }
        for name, result in forecasts.items():
            metrics[name].append(scores(result, truth, u, v))
        metrics["increment"].append(np.subtract(metrics["personal"][-1], metrics["shuffled"][-1]))
        errors = {name: float(np.square(result - truth).mean()) for name, result in forecasts.items()}
        errors["shuffled_average_model_error"] = float(np.square(pred[1:] - truth).mean())
        mse.append(errors)
        losses.append(np.average(np.asarray(observed_losses)[:, :2], axis=0, weights=np.asarray(observed_losses)[:, 2]).tolist())
    return {"pairs": len(u), "rank": RANK, "personal_steps": STEPS, "shuffle_draws": SHUFFLES,
            "personal_training_objective": "pair_assignment" if conditional else "response_cross_entropy",
            "global_training_loss": [init, final], "personal_training_loss_by_history": losses, "mse_by_history": mse,
            **{name: {"raw": summary(np.asarray(values)[:, 0].T, draws),
                      "centered": summary(np.asarray(values)[:, 1].T, draws)} for name, values in metrics.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("twin", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    (train, dev), _ = load_closed_excluded(args.twin)
    result = evaluate(train, dev, *frozen_projection(args.model, item_prompts(args.archive)), conditional=args.conditional)
    result["sources_sha256"] = {"twin": feature_digest(args.twin), "archive": feature_digest(args.archive),
                                "model": feature_digest(args.model / "model.safetensors")}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
