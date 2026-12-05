"""GPU scorer for T5 / R3 adapters with vLLM (same inputs and outputs as adapter_identity_t5.score).

Runs on a rented GPU. It never sees an IPIP-5 target: inputs.npz (adapter_identity_t5.prepare) holds only the
answers shown to the model; IPIP-5 target columns were NaN before prepare replaced them by 0, and they are never
put into a prompt (the prompt uses the history columns and the target STATEMENT text only).

Steps per model:
  1. merge the LoRA adapter into the base (peft, bf16) and save it with the adapter's tokenizer + chat template;
  2. vLLM greedy, max_tokens=1, top-20 logprobs at the answer position; the digits 1..5 are read from them
     (a digit outside the top 20 gets probability 0; the digit mass is recorded);
  3. reading format chosen by NLL on the 200 training people of split "format" only (raw / raw_space /
     raw_newline / chat), as in R3 v1.1 / T5 v1.0; technical gate digit mass > 0.9;
  4. probabilities for splits train, test4, ipip5 -> <out>.npz, record -> <out>.npz.json.
"""

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

TARGET = np.arange(20, 30)
FORMATS = ("raw", "raw_space", "raw_newline", "chat")
INSTRUCTION = ("Below are one person's ratings of personality statements on a scale from "
               "1 (disagree) to 5 (agree). Predict how this person rated the final statement. "
               "Reply with a single digit.")


def prompt(statements, history_cols, answers, target_statement):
    """Identical to adapter_identity_r3.prompt (checked by adapter_identity_t5.prepare)."""
    lines = [f"- {' '.join(statements[c].split())} → {int(answers[c])}" for c in history_cols]
    return f"{INSTRUCTION}\n\n" + "\n".join(lines) + f"\n\nFinal statement: {' '.join(target_statement.split())}\nRating:"


def _adapter_keys(adapter):
    from safetensors import safe_open
    with safe_open(str(Path(adapter) / "adapter_model.safetensors"), "pt") as f:
        return list(f.keys())


def merge(base, adapter, out):
    """Merge LoRA into the base. The base class must match the adapter's key names: Adaption trains Qwen3.5/3.6
    and Gemma-3 as multimodal wrappers (keys '...model.language_model.layers...'); loading them as a text-only
    CausalLM leaves the LoRA unmatched and PEFT silently keeps B = 0 (bug found 2026-12-05). We pick the class by
    the adapter keys and then assert that the loaded lora_B weights are non-zero."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
    keys = _adapter_keys(adapter)
    multimodal = any(".language_model." in k for k in keys)
    remapped = False
    if not multimodal and _multimodal(base):
        # Text-only LoRA keys ('base_model.model.model.layers...') on a multimodal checkpoint (Gemma-3-4b-pt, 2026-12-06):
        # rename them to the wrapper's language model ('...model.language_model.layers...'); weights are unchanged.
        from safetensors.torch import load_file, save_file
        tmp = Path(out + "-adapter"); tmp.mkdir(parents=True, exist_ok=True)
        sd = load_file(str(Path(adapter) / "adapter_model.safetensors"))
        save_file({k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers."): v
                   for k, v in sd.items()}, str(tmp / "adapter_model.safetensors"))
        for f in Path(adapter).iterdir():
            if f.name != "adapter_model.safetensors" and f.is_file():
                shutil.copy(f, tmp / f.name)
        adapter, multimodal, remapped = str(tmp), True, True
    cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = cls.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu")   # merge on CPU: frees GPU for vLLM (27B OOM, 2026-12-05)
    model = PeftModel.from_pretrained(model, adapter)
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert lora_b, "adapter loaded no LoRA modules"
    b_abs = float(sum(p.detach().abs().sum().item() for p in lora_b))
    assert b_abs > 0, "LoRA B weights are all zero after loading: adapter keys did not match the base model"
    n_lora = len(lora_b)
    model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    tok_src = adapter if (Path(adapter) / "tokenizer_config.json").exists() else base
    AutoTokenizer.from_pretrained(tok_src).save_pretrained(out)
    for extra in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"):
        for src in (Path(adapter) / extra, Path(base) / extra):
            if src.exists() and not (Path(out) / extra).exists():
                shutil.copy(src, Path(out) / extra)
    del model
    gc.collect(); torch.cuda.empty_cache()
    if remapped:
        shutil.rmtree(adapter, ignore_errors=True)
    return {"lora_B_tensors": n_lora, "lora_B_abs_sum": b_abs, "loader": cls.__name__, "adapter_key_remap": remapped}


class Reader:
    def __init__(self, model_dir, max_len=2048):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.llm = LLM(model=model_dir, enable_prefix_caching=True, max_model_len=max_len, max_logprobs=20,
                       gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0, "video": 0},
                       seed=0) if _multimodal(model_dir) else \
            LLM(model=model_dir, enable_prefix_caching=True, max_model_len=max_len, max_logprobs=20,
                gpu_memory_utilization=0.88, seed=0)
        self.params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        digits = [self.tok.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
        assert all(len(d) == 1 for d in digits), digits
        self.digits = [d[0] for d in digits]

    def render(self, text, fmt):
        if fmt == "chat":
            return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        return text + {"raw": "", "raw_space": " ", "raw_newline": "\n"}[fmt]

    def probs(self, texts, fmt):
        """(len(texts), 5) unnormalised probabilities of the digit tokens."""
        outs = self.llm.generate([self.render(t, fmt) for t in texts], self.params, use_tqdm=False)
        p = np.zeros((len(texts), 5))
        for i, o in enumerate(outs):
            lp = o.outputs[0].logprobs[0]
            for k, d in enumerate(self.digits):
                if d in lp:
                    p[i, k] = np.exp(lp[d].logprob)
        return p


def _multimodal(model_dir):
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    return "vision_config" in cfg


def texts_for(statements, hcols, shown):
    """shown (n, H, C, 50) -> flat list in order (person, history, condition, target)."""
    out = []
    n, H, C, _ = shown.shape
    for p in range(n):
        for h in range(H):
            for c in range(C):
                out.extend(prompt(statements, hcols[h], shown[p, h, c], statements[t]) for t in TARGET)
    return out


def run(args):
    data = np.load(args.inputs, allow_pickle=True)
    statements = list(data["statements"])
    hcols = [list(c) for c in data["history_cols"]]
    record = {"name": args.name, "base": args.base, "adapter": args.adapter,
              "inputs_sha256": hashlib.sha256(Path(args.inputs).read_bytes()).hexdigest()}
    t0 = time.time()
    model_dir = args.base
    if args.adapter:
        model_dir = str(Path(args.workdir) / f"merged-{args.name}")
        record["merge"] = merge(args.base, args.adapter, model_dir)
        record["merge_seconds"] = round(time.time() - t0, 1)
    try:
        reader = Reader(model_dir)
    except Exception:
        if args.adapter and not args.keep_merged:
            shutil.rmtree(model_dir, ignore_errors=True)
        raise
    record["load_seconds"] = round(time.time() - t0, 1)
    shown, y = data["shown_format"], data["fmt_targets"]
    ftexts = texts_for(statements, hcols, shown)            # (200 x 2 x 1 x 10)
    ytrue = np.repeat(y[:, None, :], len(hcols), axis=1).reshape(-1)
    formats = {}
    for fmt in FORMATS:
        p = reader.probs(ftexts, fmt)
        pt = np.clip(p[np.arange(len(p)), ytrue - 1], 1e-12, None)
        formats[fmt] = {"nll": float(-np.log(pt).mean()), "digit_mass": float(p.sum(1).mean())}
        print(args.name, fmt, formats[fmt], flush=True)
    fmt = min(formats, key=lambda f: formats[f]["nll"])
    record.update(formats=formats, format=fmt, gate_digit_mass=bool(formats[fmt]["digit_mass"] > 0.9))
    out = {}
    for split in args.splits:
        key = f"shown_{split}"
        if key not in data:
            continue
        shown = data[key]
        if args.max_people and split in ("test4", "ipip5"):
            shown = shown[:args.max_people]   # rule of 800 / first 400 (journal, before reading predictions)
        n, H, C, _ = shown.shape
        ts = time.time()
        p = reader.probs(texts_for(statements, hcols, shown), fmt).reshape(n, H, C, 10, 5)
        mass = p.sum(-1)
        out[split] = (p / np.clip(mass[..., None], 1e-12, None)).astype(np.float32)
        out[f"mass_{split}"] = mass.astype(np.float32)
        record[f"{split}_people"] = int(n)
        record[f"{split}_mean_digit_mass"] = float(mass.mean())
        record[f"{split}_valid_share"] = float((mass > 0.5).mean())
        record[f"{split}_seconds"] = round(time.time() - ts, 1)
        print(args.name, split, record[f"{split}_seconds"], "s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    record["probs_sha256"] = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    record["total_seconds"] = round(time.time() - t0, 1)
    Path(str(args.out) + ".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    if args.adapter and not args.keep_merged:
        shutil.rmtree(model_dir, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs"); ap.add_argument("base"); ap.add_argument("out")
    ap.add_argument("--adapter"); ap.add_argument("--name", required=True)
    ap.add_argument("--workdir", default="/workspace")
    ap.add_argument("--splits", nargs="+", default=["train", "test4", "ipip5"])
    ap.add_argument("--keep-merged", action="store_true")
    ap.add_argument("--max-people", type=int, default=0, help="first N test people of test4/ipip5 (0 = all)")
    run(ap.parse_args())
