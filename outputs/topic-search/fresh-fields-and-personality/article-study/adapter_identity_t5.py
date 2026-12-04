"""T5: local scoring of the amortised adapters trained on Adaption (protocol adapter-identity-t5-protocol.md).

The same code runs on CPU (2B, 4B) and on a rented GPU (9B, 27B). Individual forecasts go to work/ only.

Subcommands:
  format  ROOT BASE ADAPTER OUT.json [--people 200]
          reading-format choice on 200 training people (seed 4049; protocol "До трат" item 3):
          NLL of the true digit and digit mass for raw / raw_space / raw_newline / chat.
  score   ROOT BASE ADAPTER OUT.npz --split {train,test,ipip5} [--start --end] --fmt FMT
          expected rating over digits 1-5 for every person x history x condition (real, perm0..perm3)
          x 10 targets; also the digit log-probabilities and the digit mass.

Conditions: within-domain-and-key shuffles of the history (seed 1974, four draws per history, drawn on
the whole split, exactly as adapter_identity_r5x.jobs does for start=0). IPIP-5 histories come only from
ipip5_access.load_ipip5_inputs (targets are never read here).
Batches are right-padded, so every causal layer (attention and linear-attention alike) sees exactly the
unpadded sequence; the logits are read at the last real token.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapter_identity_audit import shuffle_within_key  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_r3 import OFFSET, prompt  # noqa: E402

TARGET = list(range(20, 30))
FORMATS = ("raw", "raw_space", "raw_newline", "chat")
PERMS = 4


def load_model(base, adapter, device, dtype):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = None
    errors = []
    for loader in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        try:
            import transformers
            model = getattr(transformers, loader).from_pretrained(base, dtype=torch_dtype)
            break
        except Exception as error:  # noqa: BLE001
            errors.append(f"{loader}: {error!r}"[:300])
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch_dtype)
    before = {n for n, _ in model.named_parameters()}
    model = PeftModel.from_pretrained(model, adapter)
    lora = [n for n, _ in model.named_parameters() if "lora_" in n]
    if not lora:
        raise RuntimeError(f"adapter attached no LoRA weights; loaders tried: {errors}")
    model = model.merge_and_unload().to(device).eval()
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    assert all(len(d) == 1 for d in digits), digits
    info = {"model_class": type(model).__name__, "lora_tensors": len(lora), "base_params": len(before)}
    return tokenizer, model, [d[0] for d in digits], info


def render(tokenizer, text, fmt):
    if fmt == "chat":
        return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    return text + {"raw": "", "raw_space": " ", "raw_newline": "\n"}[fmt]


def digit_logprobs(tokenizer, model, digits, texts, fmt, batch, device):
    """Log-probabilities over the full vocabulary at the answer position, restricted to the five digits."""
    import torch
    ids = [tokenizer(render(tokenizer, t, fmt), add_special_tokens=False).input_ids for t in texts]
    order = np.argsort([len(x) for x in ids])
    out = np.zeros((len(ids), 5), dtype=np.float32)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    for s in range(0, len(ids), batch):
        rows = order[s:s + batch]
        width = max(len(ids[r]) for r in rows)
        x = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for j, r in enumerate(rows):
            x[j, :len(ids[r])] = torch.tensor(ids[r]); mask[j, :len(ids[r])] = 1
        last = torch.tensor([len(ids[r]) - 1 for r in rows])
        with torch.no_grad():
            hidden = model.model(input_ids=x.to(device), attention_mask=mask.to(device),
                                 use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[torch.arange(len(rows)), last.to(device)])  # only the answer position
            logp = logits.float().log_softmax(-1)[:, digits]
        out[rows] = logp.cpu().numpy()
    return out


def split_people(root, split):
    train, test, statements, histories, *_ = load_ipip(root / "ipip50.zip", offset=OFFSET)
    if split == "ipip5":
        from ipip5_access import load_ipip5_inputs
        people = load_ipip5_inputs(root / "ipip50.zip")[0]
    else:
        people = {"train": train, "test": test}[split]
    return train, people, statements, histories


def conditions(people, histories):
    """Real and four within-key shuffles per history, drawn on the whole split (seed 1974)."""
    rng = np.random.default_rng(1974)
    out = []
    for cols, groups in histories:
        known = people[:, cols]
        out.append([known] + [shuffle_within_key(known, groups, rng) for _ in range(PERMS)])
    return out


def format_choice(args):
    train, _, statements, histories = split_people(args.root, "train")
    tokenizer, model, digits, info = load_model(args.base, args.adapter, args.device, args.dtype)
    chosen = np.random.default_rng(4049).choice(len(train), 200, replace=False)[: args.people]
    texts, truth = [], []
    for p in chosen:
        for cols, _ in histories:
            for t in TARGET:
                texts.append(prompt(statements, cols, train[p], statements[t])); truth.append(int(train[p, t]))
    truth = np.array(truth)
    result = {"people": len(chosen), "seed": 4049, **info, "formats": {}}
    for fmt in FORMATS:
        logp = digit_logprobs(tokenizer, model, digits, texts, fmt, args.batch, args.device)
        mass = np.exp(logp).sum(1)
        norm = logp - np.log(mass)[:, None]
        result["formats"][fmt] = {"nll": float(-logp[np.arange(len(truth)), truth - 1].mean()),
                                  "nll_renormalised": float(-norm[np.arange(len(truth)), truth - 1].mean()),
                                  "digit_mass": float(mass.mean()), "digit_mass_p05": float(np.quantile(mass, 0.05))}
        print(fmt, result["formats"][fmt], flush=True)
    result["format"] = min(result["formats"], key=lambda f: result["formats"][f]["nll"])
    result["admission_digit_mass_gt_0.9"] = result["formats"][result["format"]]["digit_mass"] > 0.9
    args.out.write_text(json.dumps(result, indent=2) + "\n")


def score(args):
    _, people, statements, histories = split_people(args.root, args.split)
    end = min(args.end or len(people), len(people))
    conds = conditions(people, histories)
    tokenizer, model, digits, info = load_model(args.base, args.adapter, args.device, args.dtype)
    n = end - args.start
    logp = np.zeros((len(histories), PERMS + 1, n, len(TARGET), 5), dtype=np.float32)
    t0 = time.time()
    for h, (cols, _) in enumerate(histories):
        for c, known in enumerate(conds[h]):
            texts = []
            for i in range(args.start, end):
                row = people[i].copy(); row[cols] = known[i]
                texts += [prompt(statements, cols, row, statements[t]) for t in TARGET]
            logp[h, c] = digit_logprobs(tokenizer, model, digits, texts, args.fmt, args.batch,
                                        args.device).reshape(n, len(TARGET), 5)
            print(json.dumps({"history": h, "condition": c, "people": n, "s": round(time.time() - t0)}), flush=True)
    probs = np.exp(logp)
    mass = probs.sum(-1)
    expected = (probs / mass[..., None]) @ np.arange(1, 6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, expected=expected, logp=logp.astype(np.float16), mass=mass.astype(np.float32),
                        start=args.start, end=end, split=args.split, fmt=args.fmt)
    summary = {"split": args.split, "start": args.start, "end": end, "fmt": args.fmt, **info,
               "digit_mass_mean": float(mass.mean()), "valid_share_mass_gt_0.5": float((mass > 0.5).mean()),
               "seconds": round(time.time() - t0)}
    Path(str(args.out) + ".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("format", "score"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path); p.add_argument("base"); p.add_argument("adapter")
        p.add_argument("out", type=Path)
        p.add_argument("--device", default="cpu"); p.add_argument("--dtype", default="bf16")
        p.add_argument("--batch", type=int, default=16)
        if name == "format":
            p.add_argument("--people", type=int, default=200)
        else:
            p.add_argument("--split", choices=("train", "test", "ipip5"), required=True)
            p.add_argument("--start", type=int, default=0); p.add_argument("--end", type=int, default=0)
            p.add_argument("--fmt", choices=FORMATS, required=True)
    args = parser.parse_args()
    {"format": format_choice, "score": score}[args.command](args)
