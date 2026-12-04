"""R3: history-conditioned fine-tuning on Adaption. Protocol: adapter-identity-r3-protocol.md (v1.0).

Subcommands:
  build   write the training CSV for IPIP-4 training respondents (local only, uploaded to Adaption)
  launch  upload the CSV as a raw dataset and start one AutoScientist run with the frozen recipe
  status  print run status and save the run record
  fetch   download the best checkpoint
  score   local evaluation on IPIP-4 test respondents (see protocol)
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapter_identity_ipip import load_ipip  # noqa: E402

OFFSET = 10800
INSTRUCTION = ("Below are one person's ratings of personality statements on a scale from "
               "1 (disagree) to 5 (agree). Predict how this person rated the final statement. "
               "Reply with a single digit.")
MODEL = "Qwen/Qwen3-4B-Base"
HYPERPARAMS = {"training_type": "lora", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
               "lora_trainable_modules": "all-linear", "n_epochs": 2, "learning_rate": 1e-4,
               "lr_scheduler_type": "cosine", "warmup_ratio": 0.03, "train_on_inputs": False}


def prompt(statements, history_cols, answers, target_statement):
    lines = [f"- {' '.join(statements[c].split())} → {int(answers[c])}" for c in history_cols]
    return f"{INSTRUCTION}\n\n" + "\n".join(lines) + f"\n\nFinal statement: {' '.join(target_statement.split())}\nRating:"


def load(root):
    train, test, statements, histories, attempted, eligible = load_ipip(root / "ipip50.zip", offset=OFFSET)
    return train, test, statements, histories, {"attempted": attempted, "eligible": eligible}


def build(args):
    train, _, statements, histories, info = load(args.root)
    target = range(20, 30)
    rows = []
    for person in train:
        for cols, _ in histories:
            for t in target:
                rows.append({"prompt": prompt(statements, cols, person, statements[t]), "completion": str(int(person[t]))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["prompt", "completion"])
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"rows": len(rows), "people": len(train), "sha256": digest, **info}))
    print(rows[0]["prompt"] + "<digit>")


def launch(args):
    from adaption import Adaption
    client = Adaption()
    dataset = client.datasets.upload_file(str(args.csv), processing_mode="raw",
                                          column_mapping={"prompt": "prompt", "completion": "completion"})
    client.datasets.wait_for_completion(dataset.dataset_id)
    run = client.autoscientist.create(dataset_id=dataset.dataset_id, model=MODEL, training_method="instruction",
                                      hyperparams=HYPERPARAMS, max_iterations=1,
                                      idempotency_key="adapter-identity-r3-v1.0")
    record = {"dataset_id": dataset.dataset_id, "run_id": run.id, "status": run.status, "model": MODEL,
              "hyperparams_requested": HYPERPARAMS, "csv_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    args.record.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def status(args):
    from adaption import Adaption
    client = Adaption()
    record = json.loads(args.record.read_text())
    run = client.autoscientist.get(record["run_id"])
    keep = {k: getattr(run, k, None) for k in ("status", "iterations_completed", "max_iterations", "best_win_rate",
                                                "download_available", "error", "model", "training_method")}
    keep["best_hyperparams"] = run.best_hyperparams.model_dump() if getattr(run, "best_hyperparams", None) else None
    keep["hyperparams"] = run.hyperparams.model_dump() if getattr(run, "hyperparams", None) else None
    record["last_status"] = keep
    args.record.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(json.dumps(keep, indent=2, default=str))


def fetch(args):
    from adaption import Adaption
    client = Adaption()
    record = json.loads(args.record.read_text())
    with client.autoscientist.with_streaming_response.download(record["run_id"]) as response:
        response.stream_to_file(str(args.out))
    try:
        record["best_launch_config"] = client.datasets.get_best_launch_config(record["dataset_id"]).model_dump()
    except Exception as error:  # the snapshot is optional for the analysis
        record["best_launch_config_error"] = repr(error)[:300]
    record["checkpoint_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.record.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(record["checkpoint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build"); b.add_argument("root", type=Path); b.add_argument("out", type=Path)
    la = sub.add_parser("launch"); la.add_argument("csv", type=Path); la.add_argument("record", type=Path)
    st = sub.add_parser("status"); st.add_argument("record", type=Path)
    fe = sub.add_parser("fetch"); fe.add_argument("record", type=Path); fe.add_argument("out", type=Path)
    args = parser.parse_args()
    {"build": build, "launch": launch, "status": status, "fetch": fetch}[args.command](args)
