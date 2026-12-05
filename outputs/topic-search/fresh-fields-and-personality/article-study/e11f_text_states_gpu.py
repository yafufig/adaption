"""E11f (plan v3.15, "Plato's key" for people): hidden states of the SAME 800 history texts as E11e for more text models.

Self-contained: needs torch, transformers, peft (adapters only), safetensors, numpy. Runs on the vast box AFTER E11e
(`--wait-for e11/E11E_DONE`); loads one model at a time with transformers and frees GPU memory after each.

Input:  ROOT/e11e/items.json (unpacked from work/v39/e11e-upload.tar; 800 records pid 0..399 x history 0..1, field
        "text" = R3 history template, no targets). Its sha256 must equal ITEMS_SHA256 (the value written by
        `v39_images.py e11e-pack` into manifest.json); the PNGs are not read.
Output: ROOT/e11/e11f-<name>.npz (float16; float32 only if a value overflows float16 -- meta.saved_dtype)
  text_mean  (2, 800, d)  mean over the text's non-special tokens of hidden_states[L//2] (mid) and hidden_states[L]
                          (last); plain text, no chat template, add_special_tokens=True, no padding, one text per
                          forward pass -- identical to e11e_crossmodal_gpu.py (text part), so e11e and e11f spaces
                          are comparable
  layers     [L//2, L]    hidden_states indices kept (index 0 = embeddings, L = last as returned by the model)
  order      JSON list "pid|h";  meta  JSON (model, loader, adapter checks, token counts, versions, timings)
Models (SPECS, small first): bases Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B (re-extraction under the same loader as the
merged adapters: check against e11e-Qwen3.5-9B text_mean), merged T5-9B-real and T5-9B-perm, base Qwen3.6-27B.
Loader: an adapter whose adapter_model.safetensors has keys with '.language_model.' (Adaption trains Qwen3.5/3.6 as
multimodal wrappers) -> base via AutoModelForImageTextToText; otherwise AutoModelForCausalLM. A base without adapter
-> AutoModelForImageTextToText if its config has a vision_config (as E11e loaded Qwen3.5-9B), else
AutoModelForCausalLM. After PeftModel.from_pretrained: sum |lora_B| must be > 0 (otherwise the keys did not match and
the "merged" model would silently equal the base) -> the spec FAILS and nothing is written; then merge_and_unload().
Checks (fail the spec): all states finite; every text has > 0 content tokens; items order pid x h.
At the end: ROOT/e11/E11F_STATUS.json and the marker ROOT/e11/E11F_DONE.

Usage on the box:
  cd /workspace/t5 && python3 e11f_text_states_gpu.py --wait-for e11/E11E_DONE       # all specs, skips finished
  python3 e11f_text_states_gpu.py --only t5-9b-real t5-9b-perm                        # subset
Local smoke test (CPU, tiny random models):
  python e11f_text_states_gpu.py --root R --device cpu --dtype float32 --limit 6 \
      --spec base:/abs/tiny  t5:/abs/tiny:/abs/tiny-adapter
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ITEMS_SHA256 = "ec4c19f17f91b740a7d770132067ba70cde095953b44720e1bb4180d8264422a"   # v3.18 pack (e11e-upload-v318.tar; texts identical to v3.9 pack 1dd6e507…, checked 2026-12-06)
POOLING = "mean over non-special tokens; plain text, no chat template, add_special_tokens=True, no padding"

# (name, base directory under ROOT/models, adapter directory under ROOT/adapters or None); small models first.
SPECS = [
    ("Qwen3.5-2B", "Qwen3.5-2B", None),
    ("Qwen3.5-4B", "Qwen3.5-4B", None),
    ("Qwen3.5-9B", "Qwen3.5-9B", None),            # check: must reproduce e11e-Qwen3.5-9B text_mean
    ("t5-9b-real", "Qwen3.5-9B", "t5-9b-real"),
    ("t5-9b-perm", "Qwen3.5-9B", "t5-9b-perm"),
    ("Qwen3.6-27B", "Qwen3.6-27B", None),
]


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a") as stream:
            stream.write(line + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_items(folder, limit=None, expected_sha=ITEMS_SHA256):
    raw = (folder / "items.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and digest != expected_sha:
        raise SystemExit(f"items.json sha256 {digest} != {expected_sha}")
    items = json.loads(raw)
    expected = [(p, h) for p in range(len(items) // 2) for h in (0, 1)]
    if [(r["pid"], r["h"]) for r in items] != expected:
        raise SystemExit("items.json order is not pid x h")
    return (items[:limit] if limit else items), digest


def adapter_keys(adapter):
    from safetensors import safe_open
    with safe_open(str(Path(adapter) / "adapter_model.safetensors"), "pt") as f:
        return list(f.keys())


def choose_loader(base, adapter):
    if adapter is not None:
        keys = adapter_keys(adapter)
        if any(".language_model." in k for k in keys):
            return "AutoModelForImageTextToText", f"adapter keys contain '.language_model.' ({len(keys)} keys)"
        return "AutoModelForCausalLM", f"adapter keys without '.language_model.' ({len(keys)} keys)"
    cfg = json.loads((Path(base) / "config.json").read_text())
    if "vision_config" in cfg:
        return "AutoModelForImageTextToText", "base config has vision_config"
    return "AutoModelForCausalLM", "base config without vision_config"


def load_model(base, adapter, dtype, device):
    import torch
    import transformers
    torch_dtype = {"bf16": torch.bfloat16, "float32": torch.float32, "fp16": torch.float16}[dtype]
    loader, why = choose_loader(base, adapter)
    model = getattr(transformers, loader).from_pretrained(base, dtype=torch_dtype, device_map=device).eval()
    info = {"loader": loader, "loader_reason": why, "model_class": type(model).__name__}
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
        nonzero = sum(int(p.detach().abs().sum().item() > 0) for p in lora_b)
        absum = float(sum(p.detach().float().abs().sum().item() for p in lora_b))
        if not lora_b or not absum > 0:
            raise RuntimeError(f"adapter {adapter}: {len(lora_b)} lora_B tensors, sum|lora_B| = {absum} "
                               "(keys did not match the base model -> the merge would equal the base)")
        model = model.merge_and_unload().eval()
        info.update({"lora_B_tensors": len(lora_b), "lora_B_nonzero": nonzero, "lora_B_abs_sum": absum,
                     "adapter_sha256": sha256_file(Path(adapter) / "adapter_model.safetensors"),
                     "merged_class": type(model).__name__})
    return model, info


def load_tokenizer(base):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(base)
    except Exception:                       # multimodal repos: the processor owns the tokenizer
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(base).tokenizer


def run_spec(name, base, adapter, args, items, logpath):
    import torch
    import transformers
    out = args.out / f"e11f-{name}.npz"
    if out.exists() and not args.force:
        log(f"skip {name} (exists)", logpath)
        return "skip"
    for p in (base, adapter):
        if p is not None and not Path(p).exists():
            log(f"MISSING {name}: {p}", logpath)
            return "missing"
    t0 = time.time()
    model, info = load_model(base, adapter, args.dtype, args.device)
    tok = load_tokenizer(base)
    n = len(items)
    res, layers, n_tok, n_content = None, None, [], []
    with torch.no_grad():
        for j, rec in enumerate(items):
            enc = tok(rec["text"], return_tensors="pt", add_special_tokens=True)
            ids = enc["input_ids"].to(args.device)
            special = tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True)
            keep = torch.tensor([s == 0 for s in special], device=args.device)
            if int(keep.sum()) == 0:
                raise RuntimeError(f"{name}: no content tokens in item {j}")
            o = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False)
            hs = o.hidden_states
            if layers is None:
                L = len(hs) - 1
                layers = [L // 2, L]
                res = np.zeros((2, n, hs[0].shape[-1]), np.float32)
            for a, li in enumerate(layers):
                res[a, j] = hs[li][0][keep].float().mean(0).cpu().numpy()
            n_tok.append(int(ids.shape[1]))
            n_content.append(int(keep.sum().item()))
            if j % 100 == 0:
                log(f"{name}: {j}/{n} ({time.time() - t0:.0f}s)", logpath)
    if not np.isfinite(res).all():
        raise RuntimeError(f"{name}: non-finite hidden states")
    arr = res.astype(np.float16)
    if not np.isfinite(arr.astype(np.float32)).all():        # keep the run; note it in meta
        log(f"{name}: float16 overflow (max |h| = {np.abs(res).max():.3g}) -> saved as float32", logpath)
        arr = res
    meta = {"name": name, "plan": "text-vs-cohort-plan-v3.15 E11f", "base": str(base),
            "adapter": None if adapter is None else str(adapter), **info, "tokenizer_class": type(tok).__name__,
            "n_layers": int(layers[-1]), "layers_kept": layers, "layer_names": ["mid", "last"],
            "hidden_size": int(res.shape[2]), "pooling": POOLING, "dtype": args.dtype, "device": args.device,
            "items_sha256": args.items_sha, "n_items": n,
            "token_counts": {"all": {"min": min(n_tok), "max": max(n_tok), "mean": float(np.mean(n_tok))},
                             "content": {"min": min(n_content), "max": max(n_content),
                                         "mean": float(np.mean(n_content))}},
            "max_abs_state": float(np.abs(res).max()), "saved_dtype": str(arr.dtype),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "seconds": round(time.time() - t0, 1), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import peft
        meta["versions"]["peft"] = peft.__version__
    except ImportError:
        pass
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, text_mean=arr, layers=np.array(layers),
             order=np.array(json.dumps([f"{r['pid']}|{r['h']}" for r in items])), meta=np.array(json.dumps(meta)))
    os.replace(tmp, out)
    log(f"done {name}: L={layers[-1]} d={res.shape[2]} {out.stat().st_size / 1e6:.1f}MB {meta['seconds']}s "
        f"loader={info['loader']} lora_B_abs_sum={info.get('lora_B_abs_sum')}", logpath)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/workspace/t5"))
    ap.add_argument("--inputs", type=Path, default=None, help="default ROOT/e11e (items.json)")
    ap.add_argument("--out", type=Path, default=None, help="default ROOT/e11")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--spec", nargs="*", default=None,
                    help="name:/abs/base[:/abs/adapter] (replaces SPECS; smoke tests)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "float32", "fp16"))
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke test)")
    ap.add_argument("--items-sha", default=ITEMS_SHA256, help="expected sha256 of items.json ('' = no check)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait-for", nargs="*", default=[], help="files (relative to ROOT) that must exist first")
    args = ap.parse_args()
    args.inputs = args.inputs or args.root / "e11e"
    args.out = args.out or args.root / "e11"
    args.out.mkdir(parents=True, exist_ok=True)
    logpath = args.out / "e11f.log"
    for f in args.wait_for:
        p = Path(f) if Path(f).is_absolute() else args.root / f
        if not p.exists():
            log(f"waiting for {p}", logpath)
        while not p.exists():
            time.sleep(30)
    items, args.items_sha = load_items(args.inputs, args.limit, args.items_sha)
    if args.spec:
        specs = []
        for s in args.spec:
            parts = s.split(":")
            specs.append((parts[0], parts[1], parts[2] if len(parts) > 2 else None))
    else:
        specs = [(n, str(args.root / "models" / b), None if a is None else str(args.root / "adapters" / a))
                 for n, b, a in SPECS]
    if args.only:
        specs = [s for s in specs if s[0] in set(args.only)]
    status = {}
    for name, base, adapter in specs:
        try:
            status[name] = run_spec(name, base, adapter, args, items, logpath)
        except Exception as exc:
            status[name] = f"FAILED {type(exc).__name__}: {exc}"
            log(f"FAILED {name}: {exc!r}", logpath)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    (args.out / "E11F_STATUS.json").write_text(json.dumps(status, indent=1))
    (args.out / "E11F_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    log(f"all done: {status}", logpath)


if __name__ == "__main__":
    main()
