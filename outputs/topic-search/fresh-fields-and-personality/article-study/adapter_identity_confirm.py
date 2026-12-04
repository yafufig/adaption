"""Run the frozen confirmation once while checking hashes of the exact inputs."""

import argparse
import json
from pathlib import Path

import torch

from adapter_identity_audit import load_twin_partition
from adapter_identity_hexaco import load_wave_data, reference_results
from adapter_identity_lora import evaluate, frozen_projection, item_prompts, response_prompts
from adapter_identity_qwen_probe import feature_digest


def confirm(manifest_path, outcome_path):
    manifest = json.loads(manifest_path.read_text())
    paths = {name: Path(entry["path"]) for name, entry in manifest.items()}
    for name, entry in manifest.items():
        if feature_digest(paths[name]) != entry["sha256"]:
            raise ValueError(f"File does not match the frozen confirmation manifest: {paths[name]}")
    if outcome_path.exists():
        raise FileExistsError(outcome_path)
    (train, test), _ = load_twin_partition(paths["twin"], "test")
    t1, t2, histories, target, statements = load_wave_data(paths["hexaco"], paths["hexaco_items"], blind=True)
    prompts = item_prompts(paths["bfi_items"])
    result = {"manifest_sha256": feature_digest(manifest_path), "twin": {}, "hexaco": {},
              "hexaco_references": reference_results(t1, t2, histories, target)}
    for model in ("qwen3", "smollm2"):
        model_path = paths[f"{model}_weights"].parent
        result["twin"][model] = evaluate(train, test, *frozen_projection(model_path, prompts))
        result["hexaco"][model] = evaluate(t1[:208], t1[208:], *frozen_projection(model_path, response_prompts(statements)),
                                          sources=histories, target=target, train_outcomes=t2[:208], dev_outcomes=t2[208:])
    with outcome_path.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    confirm(args.manifest, args.output)
