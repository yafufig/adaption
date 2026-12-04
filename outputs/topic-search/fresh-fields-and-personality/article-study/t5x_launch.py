"""Launch the v3.5 T5 variants on Adaption (plan text-vs-cohort-plan-v3.5.md).

Reuses the already uploaded `train-real` dataset of the 9B run when the base differs only in recipe, and uploads the
same CSV again for other bases (dataset ids are per organisation). Records go to t5x-runs.json (no individual data).
Usage: python t5x_launch.py CSV VARIANT [VARIANT ...]   (run through tools/adaption_env.py --slot N --)
"""

import hashlib
import json
import sys
import time
from pathlib import Path

from adaption import Adaption

HERE = Path(__file__).parent
R3 = {"training_type": "lora", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
      "lora_trainable_modules": "all-linear", "n_epochs": 2, "learning_rate": 1e-4,
      "lr_scheduler_type": "cosine", "warmup_ratio": 0.03, "train_on_inputs": False}
HP = dict(R3, lora_r=64, lora_alpha=128, n_epochs=4, learning_rate=2e-4)
VARIANTS = {
    "t5-auto-9b": ("Qwen/Qwen3.5-9B", None, 3),
    "t5-hp-9b": ("Qwen/Qwen3.5-9B", HP, 1),
    "t5-g4b": ("google/gemma-3-4b-pt", R3, 1),
    "t5-oss20b": ("openai/gpt-oss-20b", R3, 1),
    "t5-bs-9b": ("Qwen/Qwen3.5-9B", dict(R3, batch_size=8), 1),   # v3.5.1
    "t5-bs-4b": ("Qwen/Qwen3.5-4B", dict(R3, batch_size=8), 1),   # v3.5.1
}


def main():
    csv, names = Path(sys.argv[1]), sys.argv[2:]
    client = Adaption()
    import os as _os
    out = HERE / _os.environ.get("T5X_OUT", "t5x-runs.json")
    records = json.loads(out.read_text()) if out.exists() else {}
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    import os
    import re
    dataset_id = os.environ.get("T5X_DATASET")
    if not dataset_id:
        dataset = client.datasets.upload_file(str(csv), processing_mode="raw",
                                              column_mapping={"prompt": "prompt", "completion": "completion"})
        client.datasets.wait_for_completion(dataset.dataset_id)
        dataset_id = dataset.dataset_id
    for name in names:
        model, hyper, iters = VARIANTS[name]
        kwargs = dict(dataset_id=dataset_id, model=model, training_method="instruction",
                      max_iterations=iters, idempotency_key=f"{name}-v3.5" if not name.startswith("t5-bs") else f"{name}-v3.5.1")
        if hyper:
            kwargs["hyperparams"] = hyper
        if records.get(name, {}).get("run_id"):
            continue
        run, failure = None, None
        for attempt in range(12):
            try:
                run = client.autoscientist.create(**kwargs)
                break
            except Exception as error:
                wait = re.search(r"Retry after (\d+) seconds", str(error))
                failure = error
                if not wait:
                    break
                print(name, "rate limited, waiting", wait.group(1), flush=True)
                time.sleep(int(wait.group(1)) + 5)
        if run is not None:
            records[name] = {"model": model, "run_id": run.id, "dataset_id": dataset_id,
                             "hyperparams_requested": hyper, "max_iterations": iters, "csv_sha256": digest,
                             "idempotency_key": kwargs["idempotency_key"],
                             "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        else:
            records[name] = {"model": model, "error": repr(failure)[:500], "hyperparams_requested": hyper}
        print(name, json.dumps(records[name]), flush=True)
        out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
