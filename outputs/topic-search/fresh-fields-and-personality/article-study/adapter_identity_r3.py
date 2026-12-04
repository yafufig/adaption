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
    if args.perm:  # T5-perm (protocol T5 v1.0): histories shuffled within domain and key, seed 7070
        from adapter_identity_audit import shuffle_within_key
        rng = np.random.default_rng(7070)
        shuffled = train.copy()
        for cols, groups in histories:
            shuffled[:, cols] = shuffle_within_key(train[:, cols], groups, rng)
    for p_index, person in enumerate(train):
        for cols, _ in histories:
            shown = shuffled[p_index] if args.perm else person
            for t in target:
                rows.append({"prompt": prompt(statements, cols, shown, statements[t]), "completion": str(int(person[t]))})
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
    model = args.model or MODEL
    run = client.autoscientist.create(dataset_id=dataset.dataset_id, model=model, training_method="instruction",
                                      hyperparams=HYPERPARAMS, max_iterations=1,
                                      idempotency_key=args.key or "adapter-identity-r3-v1.0")
    record = {"dataset_id": dataset.dataset_id, "run_id": run.id, "status": run.status, "model": model,
              "idempotency_key": args.key or "adapter-identity-r3-v1.0",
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



def _token_prefix(tokenizer, texts):
    ids = [tokenizer(t, add_special_tokens=False).input_ids for t in texts]
    n = 0
    while all(len(x) > n for x in ids) and len({x[n] for x in ids}) == 1:
        n += 1
    return ids, n


class Scorer:
    """Expected rating over digits 1-5 for the 10 targets of one history, sharing the history prefix."""

    def __init__(self, base, adapter, threads=4):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16)
        self.model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
        self.digits = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
        assert all(len(d) == 1 for d in self.digits), self.digits
        self.digits = [d[0] for d in self.digits]

    def render(self, text, fmt):
        if fmt == "chat":
            return self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
        return text + {"raw": "", "raw_space": " ", "raw_newline": "\n"}[fmt]

    def score(self, texts, fmt):
        """Return (log-prob of all vocab at answer position restricted to digits, total digit mass)."""
        torch = self.torch
        ids, n = _token_prefix(self.tokenizer, [self.render(t, fmt) for t in texts])
        n = min(n, min(len(x) for x in ids) - 1)
        with torch.no_grad():
            prefix = torch.tensor([ids[0][:n]])
            out = self.model(prefix, use_cache=True)
            cache = out.past_key_values
            cache.batch_repeat_interleave(len(ids))
            tails = [x[n:] for x in ids]
            width = max(len(t) for t in tails)
            pad = self.tokenizer.pad_token_id or 0
            batch = torch.tensor([t + [pad] * (width - len(t)) for t in tails])
            mask = torch.ones(len(ids), n + width, dtype=torch.long)
            for row, t in enumerate(tails):
                mask[row, n + len(t):] = 0
            logits = self.model(batch, past_key_values=cache, attention_mask=mask, use_cache=False).logits
            last = torch.tensor([len(t) - 1 for t in tails])
            logp = logits[torch.arange(len(ids)), last].float().log_softmax(-1)[:, self.digits]
        return logp.numpy()


def score(args):
    from adapter_identity_audit import shuffle_within_key
    train, test, statements, histories, _ = load(args.root)
    target = list(range(20, 30))
    scorer = Scorer(args.base, args.adapter, threads=args.threads)
    out = {"formats": {}}
    # Format choice on 200 training respondents (protocol, seed 4049).
    chosen = np.random.default_rng(4049).choice(len(train), 200, replace=False)
    for fmt in ("raw", "raw_space", "raw_newline", "chat"):
        nll, mass = [], []
        for p in chosen[: args.format_people]:
            for cols, _ in histories:
                logp = scorer.score([prompt(statements, cols, train[p], statements[t]) for t in target], fmt)
                nll.extend(-logp[np.arange(10), train[p, target] - 1])
                mass.extend(np.exp(logp).sum(1))
        out["formats"][fmt] = {"nll": float(np.mean(nll)), "digit_mass": float(np.mean(mass))}
        print(fmt, out["formats"][fmt], flush=True)
    fmt = min(out["formats"], key=lambda f: out["formats"][f]["nll"])
    out["format"] = fmt
    rng = np.random.default_rng(1974)
    people = test[: args.test_people]
    expected = {"real": [], "perm": []}
    values = np.arange(1, 6)
    for h, (cols, groups) in enumerate(histories):
        known = people[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(2)]
        real, perm = [], []
        for i, person in enumerate(people):
            row = person.copy()
            p = np.exp(scorer.score([prompt(statements, cols, row, statements[t]) for t in target], fmt))
            real.append((p / p.sum(1, keepdims=True)) @ values)
            acc = []
            for draw in perms:
                row = person.copy(); row[cols] = draw[i]
                q = np.exp(scorer.score([prompt(statements, cols, row, statements[t]) for t in target], fmt))
                acc.append((q / q.sum(1, keepdims=True)) @ values)
            perm.append(np.mean(acc, axis=0))
            if i % 50 == 0:
                print("history", h, "person", i, flush=True)
        expected["real"].append(np.array(real)); expected["perm"].append(np.array(perm))
    np.save(args.local, np.array({"expected": expected, "people": len(people), "format": fmt}, dtype=object), allow_pickle=True)
    args.formats.write_text(json.dumps(out, indent=2) + "\n")


def analyze(args):
    from adapter_identity_audit import predict, shuffle_within_key, summary
    from adapter_identity_ridge_reference import pairs_and_draws
    import adapter_identity_lora as experiment
    train, test, statements, histories, info = load(args.root)
    local = np.load(args.local, allow_pickle=True).item()
    n = local["people"]
    people = test[:n]
    target = np.arange(20, 30)
    y, truth = train[:, target], people[:, target]
    u, v, draws = pairs_and_draws(people, histories)
    rng = np.random.default_rng(1974)
    pooled = np.broadcast_to(y.mean(axis=0), truth.shape)
    mse = {k: [] for k in ("ft_real", "ft_perm", "ridge", "pooled")}
    assign = {k: [] for k in ("ft_real", "ft_perm", "ridge", "ridge_perm")}
    for h, (cols, groups) in enumerate(histories):
        known = people[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(2)]
        ridge = predict(train[:, cols], known, y)
        ridge_perm = np.mean([predict(train[:, cols], p, y) for p in perms], axis=0)
        series = {"ft_real": local["expected"]["real"][h], "ft_perm": local["expected"]["perm"][h], "ridge": ridge,
                  "pooled": pooled, "ridge_perm": ridge_perm}
        for k in mse:
            mse[k].append(np.square(series[k] - truth).mean(axis=1))
        for k in assign:
            assign[k].append(experiment.scores(series[k], truth, u, v)[1])
    person = {k: np.mean(x, axis=0) for k, x in mse.items()}
    pair = {k: np.column_stack(x) for k, x in assign.items()}
    pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
    boot = lambda x: {"mean": float(x.mean()), "ci95": np.quantile(x[pdraws].mean(axis=1), [.025, .975]).tolist()}
    q1 = boot(person["ft_real"] - person["ridge"])
    lo, hi = q1["ci95"]
    q1_verdict = ("FT more accurate than ridge" if hi < -0.02 else "FT worse than ridge" if lo > 0.02 else
                  "practically equivalent" if -0.02 <= lo and hi <= 0.02 else "insufficient precision")
    q2 = summary(pair["ft_real"] - pair["ft_perm"], draws)
    result = {"protocol": "adapter-identity-r3-protocol.md v1.1", "status": "confirmatory, fresh IPIP-4",
              "people": int(n), "pairs": int(len(u)), "format": local["format"],
              "Q1_mse_ft_minus_ridge": q1, "Q1_verdict": q1_verdict,
              "Q2_centered_pairing_increment_ft": q2,
              "Q2_criterion_met": bool(q2["view_A"] > 0 and q2["view_B"] > 0 and q2["conditional_pair_bootstrap_95_ci"][0] > 0),
              "ridge_r1a_increment_same_people": summary(pair["ridge"] - pair["ridge_perm"], draws),
              "centered_assignment_ft_minus_ridge": summary(pair["ft_real"] - pair["ridge"], draws),
              "centered_assignment": {k: summary(x, draws) for k, x in pair.items()},
              "mse": {k: float(x.mean()) for k, x in person.items()},
              "mse_ft_perm_minus_ridge": boot(person["ft_perm"] - person["ridge"]),
              "mse_ft_minus_pooled": boot(person["ft_real"] - person["pooled"]), **info}
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("Q1_mse_ft_minus_ridge", "Q1_verdict", "Q2_centered_pairing_increment_ft", "Q2_criterion_met", "mse")}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build"); b.add_argument("root", type=Path); b.add_argument("out", type=Path)
    b.add_argument("--perm", action="store_true")
    la = sub.add_parser("launch"); la.add_argument("csv", type=Path); la.add_argument("record", type=Path)
    la.add_argument("--model", default=None); la.add_argument("--key", default=None)
    st = sub.add_parser("status"); st.add_argument("record", type=Path)
    fe = sub.add_parser("fetch"); fe.add_argument("record", type=Path); fe.add_argument("out", type=Path)
    sc = sub.add_parser("score"); sc.add_argument("root", type=Path); sc.add_argument("base", type=Path)
    sc.add_argument("adapter", type=Path); sc.add_argument("local", type=Path); sc.add_argument("formats", type=Path)
    sc.add_argument("--test-people", type=int, default=800); sc.add_argument("--format-people", type=int, default=200)
    sc.add_argument("--threads", type=int, default=4)
    an = sub.add_parser("analyze"); an.add_argument("root", type=Path); an.add_argument("local", type=Path)
    an.add_argument("output", type=Path)
    args = parser.parse_args()
    {"analyze": analyze, "build": build, "launch": launch, "status": status, "fetch": fetch, "score": score}[args.command](args)
