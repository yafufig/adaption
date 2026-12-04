"""Post-hoc sensitivity to forecast scaling and paired absolute-error uncertainty."""

import argparse
import json
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import rankdata

import adapter_identity_lora as experiment
from adapter_identity_audit import load_twin_partition, summary
from adapter_identity_hexaco import load_wave_data
from adapter_identity_ipip import load_ipip
from adapter_identity_qwen_probe import feature_digest


FORECASTS = ("pooled", "personal", "shuffled", "ridge", "histogram_ridge")


def unit_profile(values):
    centered = values - values.mean(axis=1, keepdims=True)
    spread = np.sqrt(np.square(centered).mean(axis=1, keepdims=True))
    return np.divide(centered, spread, out=np.zeros_like(centered), where=spread > 1e-8)


def sensitivity(train, test, model_path, prompts, *, recalibrate_wave2=False, **kwargs):
    incoming = []

    def collect(forecast, truth, u, v):
        incoming.append((forecast.copy(), truth, u, v))
        return real_scores(forecast, truth, u, v)

    real_scores = experiment.scores
    with ExitStack() as context:
        context.enter_context(patch.object(experiment, "scores", collect))
        if recalibrate_wave2:
            target = kwargs["target"]
            responses = torch.tensor(kwargs["train_outcomes"][:, target], dtype=torch.float32)
            if not torch.isfinite(responses).all() or responses.min() < 1 or responses.max() > 5:
                raise ValueError("Invalid training-wave outcomes for calibration")
            scale = torch.arange(1, 6, dtype=torch.float32)
            masses = (1 - (responses[..., None] - scale).abs()).clamp_min(0).mean(dim=0)
            original_fit = experiment.fit_lora
            applied = False

            def fit_with_calibration(features, base, targets, *args, **kw):
                nonlocal applied
                if not applied:
                    if targets.shape != (1, train.shape[1], 5):
                        raise ValueError("Training-wave calibration must be applied to the pooled adapter")
                    targets = targets.clone()
                    targets[0, target] = masses
                    applied = True
                return original_fit(features, base, targets, *args, **kw)

            context.enter_context(patch.object(experiment, "fit_lora", fit_with_calibration))
        core = experiment.evaluate(train, test, *experiment.frozen_projection(model_path, prompts), **kwargs)
    if len(incoming) != 2 * len(FORECASTS):
        raise ValueError("The frozen evaluator did not emit the expected forecasts")
    errors = []
    shapes = []
    ranks = []
    for history in range(2):
        batch = incoming[history * len(FORECASTS): (history + 1) * len(FORECASTS)]
        _, truth, u, v = batch[0]
        forecasts = dict(zip(FORECASTS, (x[0] for x in batch), strict=True))
        error = {name: np.square(values - truth).mean(axis=1) for name, values in forecasts.items()}
        errors.append({baseline: error["personal"] - error[baseline] for baseline in ("pooled", "ridge", "histogram_ridge")})
        shape = {name: real_scores(unit_profile(values), unit_profile(truth), u, v)[1]
                 for name, values in forecasts.items() if name in ("personal", "shuffled")}
        rank = {name: real_scores(unit_profile(rankdata(values, axis=1)), unit_profile(rankdata(truth, axis=1)), u, v)[1]
                for name, values in forecasts.items() if name in ("personal", "shuffled")}
        shapes.append(shape["personal"] - shape["shuffled"])
        ranks.append(rank["personal"] - rank["shuffled"])
    rng = np.random.default_rng(42)
    pairs = rng.integers(len(u), size=(10000, len(u)))
    people = rng.integers(len(test), size=(10000, len(test)))
    return {"frozen_metrics": core,
            "qwen_personal_minus_control_mse": {baseline: summary(np.column_stack([e[baseline] for e in errors]), people)
                                               for baseline in errors[0]},
            "increment_on_unit_profile": summary(np.column_stack(shapes), pairs),
            "increment_on_rank_profile": summary(np.column_stack(ranks), pairs),
            "people": len(test), "pairs": len(u)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("twin", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=("twin", "hexaco", "ipip", "100np"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--ipip-offset", type=int, choices=(0, 3600), default=0)
    parser.add_argument("--calibrate-pooled-wave2", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.root
    model = args.model or root / "qwen3-0.6b"
    if args.calibrate_pooled_wave2 and args.dataset not in ("hexaco", "100np"):
        parser.error("The pooled Wave 2 control requires a retest dataset")
    if args.dataset == "twin":
        (train, test), _ = load_twin_partition(args.twin, "test")
        result = sensitivity(train, test, model, experiment.item_prompts(root / "brockbank-pinned.zip"))
    elif args.dataset == "hexaco":
        t1, t2, sources, target, items = load_wave_data(root / "hexaco100-retest.xlsx", root / "hexaco100-properties.csv", blind=True)
        result = sensitivity(t1[:208], t1[208:], model, experiment.response_prompts(items), sources=sources,
                             target=target, train_outcomes=t2[:208], dev_outcomes=t2[208:],
                             recalibrate_wave2=args.calibrate_pooled_wave2)
    elif args.dataset == "ipip":
        train, test, items, sources, _, _ = load_ipip(root / "ipip50.zip", offset=args.ipip_offset)
        result = sensitivity(train, test, model, experiment.response_prompts(items), sources=sources, target=np.arange(20, 30))
    else:
        from adapter_identity_100np import load_cohort

        train, test, t2_train, t2_test, sources, target, items, _ = load_cohort(root / "100np.RData")
        result = sensitivity(train, test, model, experiment.response_prompts(items), sources=sources,
                             target=target, train_outcomes=t2_train, dev_outcomes=t2_test,
                             recalibrate_wave2=args.calibrate_pooled_wave2)
    result["model_weights_sha256"] = feature_digest(model / "model.safetensors")
    result["recalibrated_pooled_wave2"] = args.calibrate_pooled_wave2
    if args.dataset == "ipip":
        result["ipip_offset"] = args.ipip_offset
        result["data_sha256"] = feature_digest(root / "ipip50.zip")
    elif args.dataset == "100np":
        result["data_sha256"] = feature_digest(root / "100np.RData")
    with args.output.open("x") as output:
        output.write(json.dumps({args.dataset: result}, indent=2, allow_nan=False) + "\n")
