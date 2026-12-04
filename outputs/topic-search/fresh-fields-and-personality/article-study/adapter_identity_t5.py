"""T5 / R3 evaluation of downloaded Adaption adapters (protocol adapter-identity-t5-protocol.md v1.0, R3 v1.1).

Two stages, so that the GPU machine never sees an IPIP-5 target:
  prepare  (local)  writes work/t5/inputs.npz: statements, histories and the answers SHOWN to the model for
                    split "format" (200 IPIP-4 training people, seed 4049, real history, true targets for NLL),
                    "train"  (IPIP-4 training people 0..399, real history; for T5-stack and the scale k),
                    "test4"  (1 600 IPIP-4 test people, real + 4 within-key shuffles, seed 1974),
                    "ipip5"  (1 600 IPIP-5 test people, real + 4 shuffles; histories from
                              ipip5_access.load_ipip5_inputs, target columns are never read).
  score    (GPU)    loads base + LoRA adapter, picks the reading format on split "format" only (lowest NLL among
                    raw / raw_space / raw_newline / chat; technical gate: digit mass > 0.9), then writes the
                    probabilities of digits 1..5 for every split: work/t5/probs-<name>.npz.
Shuffles: one rng(1974) per split, history by history, 4 draws over all people of the split (as R5 and R7).
The prompt is adapter_identity_r3.prompt, unchanged (protocol: same template as R3).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

TARGET = np.arange(20, 30)
SHUFFLES = 4
FORMATS = ("raw", "raw_space", "raw_newline", "chat")
INSTRUCTION = ("Below are one person's ratings of personality statements on a scale from "
               "1 (disagree) to 5 (agree). Predict how this person rated the final statement. "
               "Reply with a single digit.")


def prompt(statements, history_cols, answers, target_statement):
    """Identical to adapter_identity_r3.prompt (kept here so the GPU machine needs only this file)."""
    lines = [f"- {' '.join(statements[c].split())} → {int(answers[c])}" for c in history_cols]
    return f"{INSTRUCTION}\n\n" + "\n".join(lines) + f"\n\nFinal statement: {' '.join(target_statement.split())}\nRating:"


def shown_answers(people, histories, shuffles):
    """(n, n_histories, 1 + shuffles, 50) answers shown to the model; condition 0 is the real history."""
    from adapter_identity_audit import shuffle_within_key
    rng = np.random.default_rng(1974)
    out = np.repeat(people[:, None, None, :], len(histories), axis=1).repeat(1 + shuffles, axis=2).copy()
    for h, (cols, groups) in enumerate(histories):
        known = people[:, cols]
        for d in range(shuffles):
            out[:, h, d + 1][:, cols] = shuffle_within_key(known, groups, rng)
    return out


def prepare(args):
    from adapter_identity_ipip import load_ipip
    from adapter_identity_r3 import prompt as r3_prompt
    train, test, statements, histories, *_ = load_ipip(args.archive, offset=10800)
    hist = [(np.asarray(c), [np.asarray(g) for g in gs]) for c, gs in histories]
    fmt_people = np.random.default_rng(4049).choice(len(train), 200, replace=False)
    splits = {
        "format": shown_answers(train[fmt_people].astype(float), hist, 0),
        "train": shown_answers(train[:400].astype(float), hist, 0),
        "test4": shown_answers(test.astype(float), hist, SHUFFLES),
    }
    fmt_targets = train[fmt_people][:, TARGET].astype(int)
    if not args.no_ipip5:
        from ipip5_access import load_ipip5_inputs
        inputs, prompts5, histories5, *_ = load_ipip5_inputs(args.archive)
        assert list(prompts5) == list(statements), "IPIP-5 statements differ from load_ipip order"
        assert np.isnan(inputs[:, TARGET]).all(), "IPIP-5 target columns must be empty"
        x5 = np.nan_to_num(inputs, nan=0.0)          # target columns are never shown (prompt uses history cols)
        splits["ipip5"] = shown_answers(x5, hist, SHUFFLES)
    # The template must be byte-identical to R3.
    probe = splits["format"][0, 0, 0]
    assert prompt(statements, hist[0][0], probe, statements[20]) == r3_prompt(statements, hist[0][0], probe, statements[20])
    payload = {f"shown_{k}": v.astype(np.int8) for k, v in splits.items()}
    payload.update(statements=np.array(statements, dtype=object), fmt_targets=fmt_targets,
                   history_cols=np.array([c for c, _ in hist]), fmt_people=fmt_people)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload, allow_pickle=True)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"out": str(args.out), "sha256": digest, **{k: list(v.shape) for k, v in splits.items()}}))


class Scorer:
    """Probabilities over digits 1..5 at the answer position; a person-history is one batch of
    (conditions x 10 targets) sequences sharing a token prefix (computed once per condition)."""

    def __init__(self, base, adapter, device, dtype="bfloat16"):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.device = torch, device
        # The Adaption checkpoint ships the tokenizer and chat template used in training; prefer them.
        source = adapter if adapter and (Path(adapter) / "tokenizer_config.json").exists() else base
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.tokenizer_source = str(source)
        model = self._load(base, getattr(torch, dtype))
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            n_lora = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
            assert n_lora > 0, "adapter loaded no LoRA weights"
            self.lora_tensors = n_lora
            model = model.merge_and_unload()
        self.model = model.to(device).eval()
        digits = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
        assert all(len(d) == 1 for d in digits), digits
        self.digits = [d[0] for d in digits]
        self.pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.use_cache = True

    def _load(self, base, dtype):
        from transformers import AutoModelForCausalLM
        try:
            return AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText.from_pretrained(base, dtype=dtype)

    def render(self, text, fmt):
        if fmt == "chat":
            return self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
        return text + {"raw": "", "raw_space": " ", "raw_newline": "\n"}[fmt]

    def _full(self, ids):
        """Reference path: right-padded full sequences, logits at the last real token."""
        torch = self.torch
        width = max(len(x) for x in ids)
        batch = torch.tensor([x + [self.pad] * (width - len(x)) for x in ids], device=self.device)
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids], device=self.device)
        logits = self.model(input_ids=batch, attention_mask=mask, use_cache=False).logits
        last = torch.tensor([len(x) - 1 for x in ids], device=self.device)
        return logits[torch.arange(len(ids), device=self.device), last].float().log_softmax(-1)[:, self.digits]

    def _cached(self, groups):
        """groups: list (conditions) of lists (targets) of token ids. One shared prefix length n for all."""
        torch = self.torch
        n = min(_common_prefix(g) for g in groups)
        n = min(n, min(len(x) for g in groups for x in g) - 1)
        heads = torch.tensor([g[0][:n] for g in groups], device=self.device)
        for g in groups:
            assert all(x[:n] == g[0][:n] for x in g)
        out = self.model(input_ids=heads, use_cache=True)
        cache = out.past_key_values
        per = len(groups[0])
        cache.batch_repeat_interleave(per)
        tails = [x[n:] for g in groups for x in g]
        width = max(len(t) for t in tails)
        batch = torch.tensor([t + [self.pad] * (width - len(t)) for t in tails], device=self.device)
        mask = torch.ones(len(tails), n + width, dtype=torch.long, device=self.device)
        for row, t in enumerate(tails):
            mask[row, n + len(t):] = 0
        logits = self.model(input_ids=batch, past_key_values=cache, attention_mask=mask, use_cache=False).logits
        last = torch.tensor([len(t) - 1 for t in tails], device=self.device)
        return logits[torch.arange(len(tails), device=self.device), last].float().log_softmax(-1)[:, self.digits]

    def score(self, texts_by_condition, fmt):
        """Return log-probs (conditions, targets, 5) restricted to the digit tokens (not renormalised)."""
        ids = [[self.tokenizer(self.render(t, fmt), add_special_tokens=False).input_ids for t in g]
               for g in texts_by_condition]
        with self.torch.no_grad():
            if self.use_cache:
                logp = self._cached(ids)
            else:
                logp = self._full([x for g in ids for x in g])
        return logp.cpu().numpy().reshape(len(ids), len(ids[0]), 5)

    def validate_cache(self, texts_by_condition, fmt, tol=0.02):
        """Cached and full paths must agree; otherwise fall back to the full path for the whole run."""
        ids = [[self.tokenizer(self.render(t, fmt), add_special_tokens=False).input_ids for t in g]
               for g in texts_by_condition]
        with self.torch.no_grad():
            try:
                a = np.exp(self._cached(ids).cpu().numpy())
            except Exception as error:  # hybrid caches (linear attention) may not support repeat
                print(f"cache path failed ({type(error).__name__}: {error}); using full sequences", flush=True)
                self.use_cache = False
                return {"cache": False, "reason": repr(error)[:200]}
            b = np.exp(self._full([x for g in ids for x in g]).cpu().numpy())
        diff = float(np.abs(a - b).max())
        self.use_cache = diff < tol
        print(f"cache check fmt={fmt}: max |p_cached - p_full| = {diff:.4g} -> cache={self.use_cache}", flush=True)
        return {"cache": self.use_cache, "max_abs_diff": diff}


def _common_prefix(seqs):
    n = 0
    while all(len(x) > n for x in seqs) and len({x[n] for x in seqs}) == 1:
        n += 1
    return n


def texts(statements, cols, shown_conditions):
    return [[prompt(statements, cols, row, statements[t]) for t in TARGET] for row in shown_conditions]


def score(args):
    import torch
    data = np.load(args.inputs, allow_pickle=True)
    statements = list(data["statements"])
    hcols = [list(c) for c in data["history_cols"]]
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    scorer = Scorer(args.base, args.adapter, device)
    record = {"name": args.name, "base": args.base, "adapter": args.adapter, "device": device,
              "lora_tensors": getattr(scorer, "lora_tensors", 0), "load_seconds": round(time.time() - t0, 1)}
    if args.adapter:
        record["adapter_sha256"] = _dir_digest(Path(args.adapter))
    # Format choice on the 200 training people only (protocol T5 v1.0 / R3 v1.1).
    shown, y = data["shown_format"], data["fmt_targets"]
    record["cache_check"] = scorer.validate_cache(texts(statements, hcols[0], shown[0, 0][:1]), "raw")
    formats = {}
    for fmt in FORMATS:
        nll, mass = [], []
        for p in range(len(shown) if not args.quick else 8):
            for h, cols in enumerate(hcols):
                logp = scorer.score(texts(statements, cols, shown[p, h][:1]), fmt)[0]
                nll.extend(-logp[np.arange(10), y[p] - 1])
                mass.extend(np.exp(logp).sum(1))
        formats[fmt] = {"nll": float(np.mean(nll)), "digit_mass": float(np.mean(mass))}
        print(args.name, fmt, formats[fmt], flush=True)
    fmt = min(formats, key=lambda f: formats[f]["nll"])
    record.update(formats=formats, format=fmt, gate_digit_mass=bool(formats[fmt]["digit_mass"] > 0.9))
    out = {}
    for split in args.splits:
        key = f"shown_{split}"
        if key not in data:
            continue
        shown = data[key]
        n = len(shown) if not args.quick else 4
        probs = np.zeros((n, len(hcols), shown.shape[2], 10, 5), dtype=np.float32)
        mass = np.zeros((n, len(hcols), shown.shape[2], 10), dtype=np.float32)
        ts = time.time()
        for p in range(n):
            for h, cols in enumerate(hcols):
                q = np.exp(scorer.score(texts(statements, cols, shown[p, h]), fmt))
                mass[p, h] = q.sum(-1)
                probs[p, h] = q / q.sum(-1, keepdims=True)
            if p % 100 == 0:
                print(args.name, split, p, f"{time.time() - ts:.0f}s", flush=True)
        out[split] = probs
        out[f"mass_{split}"] = mass
        record[f"{split}_people"] = int(n)
        record[f"{split}_mean_digit_mass"] = float(mass.mean())
        record[f"{split}_valid_share"] = float((mass > 0.5).mean())
        record[f"{split}_seconds"] = round(time.time() - ts, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    record["probs_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    record["inputs_sha256"] = hashlib.sha256(Path(args.inputs).read_bytes()).hexdigest()
    Path(str(args.out) + ".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def _dir_digest(path):
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--archive", type=Path, default=Path(__file__).resolve().parents[4] / "work/adapter-evidence/ipip50.zip")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[4] / "work/t5/inputs.npz")
    p.add_argument("--no-ipip5", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("inputs", type=Path); s.add_argument("base"); s.add_argument("out", type=Path)
    s.add_argument("--adapter"); s.add_argument("--name", default="model"); s.add_argument("--device")
    s.add_argument("--splits", nargs="+", default=["train", "test4", "ipip5"])
    s.add_argument("--quick", action="store_true", help="smoke test on a few people")
    a = parser.parse_args()
    {"prepare": prepare, "score": score}[a.command](a)
