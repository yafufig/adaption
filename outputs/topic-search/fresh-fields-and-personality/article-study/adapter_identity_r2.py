"""R2: does a personal LoRA add to ridge? Protocol: adapter-identity-r2-protocol.md (v1.0).

Reuses the frozen recipe in adapter_identity_lora.evaluate. Personal adapters are also fitted on the
training respondents so that stacking weights are estimated without test data. Aggregates only go to
the JSON output; per-person forecasts go to a local directory outside the repository.
"""

import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import adapter_identity_lora as experiment
from adapter_identity_audit import predict, summary
from adapter_identity_qwen_probe import feature_digest
from adapter_identity_ridge_reference import pairs_and_draws

NAMES = ("pooled", "personal", "shuffled", "ridge", "histogram_ridge")
THRESHOLD = 0.005


def frozen_projection_bf16(model_path, prompts):
    """Same cache as experiment.frozen_projection, with a bfloat16 forward pass."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16).eval()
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
    hooks = [layer.mlp.down_proj.register_forward_hook(lambda _, a, o: frozen.__setitem__("projection_input", a[0][index].float())),
             model.model.norm.register_forward_pre_hook(lambda _, a: frozen.__setitem__("hidden", a[0][index].float()))]
    with torch.no_grad():
        expected = model(**inputs, use_cache=False).logits[index][:, choices].float()
    for hook in hooks:
        hook.remove()
    norm = copy.deepcopy(model.model.norm).float()
    weights = model.lm_head.weight[choices].detach().float()

    def choice_logits(hidden):
        return F.linear(norm(hidden), weights)

    check = {"logit_max_abs_diff_no_update": float((choice_logits(frozen["hidden"]) - expected).abs().max())}
    with torch.no_grad():
        emulated = F.linear(model.model.norm(frozen["hidden"].bfloat16()), model.lm_head.weight[choices]).float()
    check["bf16_head_emulation_max_abs_diff"] = float((emulated - expected).abs().max())
    with torch.random.fork_rng():
        torch.manual_seed(50)
        a = torch.randn(experiment.RANK, layer.mlp.down_proj.in_features) * 0.02
        b = torch.randn(layer.mlp.down_proj.out_features, experiment.RANK) * 0.02
    hook = layer.mlp.down_proj.register_forward_hook(
        lambda _, args, out: out + F.linear(F.linear(args[0], a.bfloat16()), b.bfloat16()))
    with torch.no_grad():
        expected = model(**inputs, use_cache=False).logits[index][:, choices].float()
    hook.remove()
    actual = choice_logits(frozen["hidden"] + F.linear(F.linear(frozen["projection_input"], a), b))
    check["logit_max_abs_diff_random_update"] = float((actual - expected).abs().max())
    del model
    if check["bf16_head_emulation_max_abs_diff"] > 1e-3:  # protocol v1.1
        raise ValueError(f"bfloat16 cache does not reproduce the full model: {check}")
    return (frozen["projection_input"], frozen["hidden"], choice_logits), check


def run_frozen(train, dev, projection, **kwargs):
    forecasts, summaries = [], []
    original_scores = experiment.scores

    def keep_scores(predictions, truth, u, v):
        forecasts.append(np.array(predictions))
        return original_scores(predictions, truth, u, v)

    def keep_summary(values, draws):
        summaries.append(np.array(values))
        return summary(values, draws)

    with patch.object(experiment, "scores", keep_scores), patch.object(experiment, "summary", keep_summary):
        run = experiment.evaluate(train, dev, *projection, **kwargs)
    per_source = [dict(zip(NAMES, forecasts[5 * s:5 * s + 5])) for s in range(len(forecasts) // 5)]
    increment = summaries[11]  # order: pooled, personal, shuffled, ridge, histogram_ridge, increment x (raw, centered)
    return run, per_source, increment


def cross_fitted_ridge(train, sources, y):
    out = []
    for source, _ in sources:
        x = train[:, source]
        pred = np.zeros_like(y, dtype=float)
        for fit, hold in KFold(5, shuffle=True, random_state=1221).split(x):
            pred[hold] = predict(x[fit], x[hold], y[fit])
        out.append(pred)
    return out


def stack(train_cols, y_train, test_cols):
    pred = np.zeros((test_cols[0].shape[0], y_train.shape[1]))
    coefficients = []
    for j in range(y_train.shape[1]):
        model = LinearRegression().fit(np.column_stack([c[:, j] for c in train_cols]), y_train[:, j])
        pred[:, j] = model.predict(np.column_stack([c[:, j] for c in test_cols]))
        coefficients.append([float(model.intercept_), *map(float, model.coef_)])
    return pred, coefficients


def bootstrap_people(values, n):
    draws = np.random.default_rng(42).integers(n, size=(10000, n))
    return {"mean": float(values.mean()), "ci95": np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()}


def r2(train, test, projection, *, sources, target, train_outcomes=None, test_outcomes=None):
    train_outcomes = train if train_outcomes is None else train_outcomes
    test_outcomes = test if test_outcomes is None else test_outcomes
    y_train, y_test = train_outcomes[:, target], test_outcomes[:, target]
    kwargs = dict(sources=sources, target=target)
    run_test, test_forecasts, increment = run_frozen(train, test, projection, train_outcomes=train_outcomes,
                                                     dev_outcomes=test_outcomes, **kwargs)
    _, train_forecasts, _ = run_frozen(train, train, projection, train_outcomes=train_outcomes,
                                       dev_outcomes=train_outcomes, **kwargs)
    ridge_cv = cross_fitted_ridge(train, sources, y_train)
    u, v, pair_draws = pairs_and_draws(test, sources)
    mse = {name: [] for name in ("ridge", "personal", "shuffled", "pooled", "stack_real", "stack_shuffled")}
    assign = {name: [] for name in ("ridge", "stack_real", "stack_shuffled")}
    coefficients = []
    for s in range(len(sources)):
        test_f, train_f = test_forecasts[s], train_forecasts[s]
        real, c_real = stack([ridge_cv[s], train_f["personal"]], y_train, [test_f["ridge"], test_f["personal"]])
        shuf, c_shuf = stack([ridge_cv[s], train_f["shuffled"]], y_train, [test_f["ridge"], test_f["shuffled"]])
        coefficients.append({"stack_real": c_real, "stack_shuffled": c_shuf})
        series = {"ridge": test_f["ridge"], "personal": test_f["personal"], "shuffled": test_f["shuffled"],
                  "pooled": test_f["pooled"], "stack_real": real, "stack_shuffled": shuf}
        for name, pred in series.items():
            mse[name].append(np.square(pred - y_test).mean(axis=1))
        for name in assign:
            assign[name].append(experiment.scores(series[name], y_test, u, v)[1])
    person = {name: np.mean(values, axis=0) for name, values in mse.items()}
    pair = {name: np.column_stack(values) for name, values in assign.items()}
    n = len(test)
    p1 = bootstrap_people(person["stack_real"] - person["ridge"], n)
    p2 = bootstrap_people(person["stack_real"] - person["stack_shuffled"], n)
    p3 = summary(increment, pair_draws)
    if p1["ci95"][1] < -THRESHOLD and p2["ci95"][1] < 0:
        verdict = "B confirmed: LoRA adds pairing-dependent information to ridge"
    elif p1["ci95"][1] < 0:
        verdict = "partial B: LoRA adds to ridge, but the gain is below threshold or not shown to need pairing"
    elif p1["ci95"][0] >= -THRESHOLD and (p1["ci95"][1] <= THRESHOLD or p1["ci95"][0] > 0):
        verdict = "A confirmed: no practically relevant addition to ridge"
    else:
        verdict = "insufficient precision"
    p3_met = p3["view_A"] > 0 and p3["view_B"] > 0 and p3["conditional_pair_bootstrap_95_ci"][0] > 0
    return {
        "people": n, "pairs": len(u),
        "P1_mse_stack_real_minus_ridge": p1,
        "P2_mse_stack_real_minus_stack_shuffled": p2,
        "P3_centered_pairing_increment": p3, "P3_criterion_met": bool(p3_met),
        "verdict_P1_P2": verdict,
        "mse": {name: float(values.mean()) for name, values in person.items()},
        "mse_stack_shuffled_minus_ridge": bootstrap_people(person["stack_shuffled"] - person["ridge"], n),
        "centered_assignment_minus_ridge": {name: summary(pair[name] - pair["ridge"], pair_draws)
                                            for name in ("stack_real", "stack_shuffled")},
        "centered_assignment": {name: summary(pair[name], pair_draws) for name in pair},
        "stack_coefficients_by_history": coefficients,
        "frozen_run_mse_by_history": run_test["mse_by_history"],
    }, {"test_forecasts": test_forecasts, "train_forecasts": train_forecasts, "ridge_cv": ridge_cv, "u": u, "v": v}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("corpus", choices=("ipip3", "ipip1", "ipip2", "ipip4", "100np"))
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.local.mkdir(parents=True, exist_ok=True)
    if args.corpus.startswith("ipip"):
        from adapter_identity_ipip import load_ipip
        offset = {"ipip1": 0, "ipip2": 3600, "ipip3": 7200, "ipip4": 10800}[args.corpus]
        train, test, items, sources, attempted, eligible = load_ipip(args.root / "ipip50.zip", offset=offset)
        data = dict(sources=sources, target=np.arange(20, 30))
        info = {"offset": offset, "attempted_rows": attempted, "eligible_rows": eligible,
                "data_sha256": feature_digest(args.root / "ipip50.zip")}
    else:
        from adapter_identity_100np import load_cohort
        train, test, t2_train, t2_test, sources, target, items, cohort = load_cohort(args.root / "100np.RData")
        data = dict(sources=sources, target=target, train_outcomes=t2_train, test_outcomes=t2_test)
        info = {"cohort": cohort, "data_sha256": feature_digest(args.root / "100np.RData")}
    prompts = experiment.response_prompts(items)
    if args.bf16:
        projection, check = frozen_projection_bf16(args.model, prompts)
    else:
        projection, check = experiment.frozen_projection(args.model, prompts), {"float32_checks": "asserted at 1e-5"}
    weights = sorted(args.model.glob("*.safetensors"))
    result, local = r2(train, test, projection, **data)
    result.update({"protocol": "adapter-identity-r2-protocol.md v1.0",
                   "status": {"ipip3": "confirmatory", "ipip4": "confirmatory replication under R4 protocol v1.0"}.get(
                       args.corpus, "exploratory re-analysis of opened data"),
                   "corpus": args.corpus, "model": args.model.name, "bf16_forward": args.bf16, "cache_check": check,
                   "weights_sha256": {w.name: feature_digest(w) for w in weights}, **info})
    np.save(args.local / f"r2-{args.corpus}-{args.model.name}.npy", np.array(local, dtype=object), allow_pickle=True)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
