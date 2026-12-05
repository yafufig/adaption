"""E11e (plan v3.9, v3.13, v3.18): hidden states of the SAME person history given as text and as pictures, on the vast box.

Self-contained: needs torch, transformers (AutoProcessor, AutoModelForImageTextToText), pillow, numpy. Runs AFTER the
vLLM queues and the E11 item script (it loads one model at a time with transformers and frees GPU memory after it).

Inputs: /workspace/t5/e11e/ (unpacked from work/v39/e11e-upload.tar and, for v3.18, e11e-upload-v318.tar on top of it;
made by `v39_images.py e11e-pack [--set v318]`)
  items.json     800 records in the order pid 0..399 x history 0..1: {"pid", "h", "text", "l1a", "l6"} and, from v3.18,
                 also "l2a", "l2b", "l3", "l1agg" (paths of the glyph PNGs)
                 text = R3 history template (instruction sentence + 20 lines "- <statement> → <rating>"); no targets
  img/*.png      L1a bars with item labels (768 px), L6 rich 3D (nu = 0, 256 px); v3.18 glyphs of the six-number
                 history profile, 256 px, audit geometry: L2a Chernoff face, L2b Andrews curve, L3 colour field,
                 L1a-agg bars of the six aggregates
  manifest.json  sha256 of items.json and of every PNG (checked before anything runs)
Parts (one model load serves all pending parts; a part whose npz exists is skipped unless --force):
  base  -> /workspace/t5/e11/e11e-<name>.npz        (format unchanged from v3.9)
  v318  -> /workspace/t5/e11/e11e-<name>-v318.npz   (only if every item has the four v3.18 keys; no text_mean)
Arrays (float16):
  text_mean   (n_keep, 800, d)  [base] mean over the text's non-special tokens (plain text, no chat template,
                                add_special_tokens=True), as in e11_hidden_states_gpu.py
  <kind>_mean (n_keep, 800, d)  picture alone: mean over the IMAGE-TOKEN positions of the language model's hidden states
                                (kind = l1a, l6 [base]; l2a, l2b, l3, l1agg [v318])
  <kind>_all  (2, 800, d)       mean over all positions of the picture prompt (descriptive; layers mid and last only)
  <kind>_vis  (800, dv)         mean of the vision tower output (get_image_features; descriptive, absent if the call
                                fails for the model class)
  layers      hidden_states indices kept: L//4, L//2, 3L//4, L (index 0 = embeddings, L = last)
  order       JSON list "pid|h";  meta  JSON (model, part, kinds, layer counts, token counts, image-token counts, versions)
I-JEPA (plan v3.13, H18; vision without language; Assran et al. 2023): checkpoint facebook/ijepa_vith14_1k (HF,
library transformers, IJepaModel, ViT-H/14, 224 px, ViTImageProcessor as published), downloaded on the box into
ROOT/models/ijepa_vith14_1k if absent; run AFTER the multimodal LLMs. Feature = mean over the patch tokens of the last
layer (last_hidden_state; I-JEPA has no CLS token) -> e11e-ijepa_vith14_1k.npz with l1a_mean, l6_mean of shape
(1, 800, 1280), layers = [32]; v3.18 part -> e11e-ijepa_vith14_1k-v318.npz with l2a/l2b/l3/l1agg_mean. The official
224 px preprocessing is used unchanged (the 768 px L1a chart is downscaled; its item labels are then barely legible:
part of what "vision without language" means here).
Picture prompt = the processor's own image placeholder and nothing else: Qwen-VL family
"<|vision_start|><|image_pad|><|vision_end|>", Gemma 3 the processor's boi_token (expanded by the processor).
Checks (fail the spec, nothing written): every picture has > 0 image tokens; all hidden states finite. Varying
image-token counts within a kind are logged as a warning.
Markers in ROOT/e11: E11E_STATUS.json (merged over runs), E11E_DONE (end of every run), E11E_V318_DONE (end of a run
in which the v318 part is finished or skipped as existing for every model).

Usage on the box:
  cd /workspace/t5 && tar xf e11e-upload.tar && tar xf e11e-upload-v318.tar   # -> /workspace/t5/e11e/
  python3 e11e/e11e_crossmodal_gpu.py --wait-for e11/E11_DONE                  # all models, all parts, skips finished
  python3 e11e/e11e_crossmodal_gpu.py --parts v318                             # glyphs only (base npz already there)
  python3 e11e/e11e_crossmodal_gpu.py --only ijepa_vith14_1k                   # I-JEPA only
Local smoke test (CPU, tiny random models):
  python e11e_crossmodal_gpu.py --root R --spec tiny:/abs/model --jepa /abs/tiny-ijepa --device cpu --dtype float32 --limit 6
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SPECS = [("gemma-3-4b-pt", "gemma-3-4b-pt"), ("Qwen3.5-9B", "Qwen3.5-9B")]
JEPA = ("ijepa_vith14_1k", "facebook/ijepa_vith14_1k")        # (name, HF id), plan v3.13
QWEN_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
KINDS = {"base": ("l1a", "l6"), "v318": ("l2a", "l2b", "l3", "l1agg")}
SUFFIX = {"base": "", "v318": "-v318"}


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a") as stream:
            stream.write(line + "\n")


def load_items(folder, limit=None):
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "items.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["items_sha256"]:
        raise SystemExit("items.json sha256 mismatch")
    for rel, sha in manifest["files"].items():
        if hashlib.sha256((folder / rel).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{rel}: sha256 mismatch")
    items = json.loads(raw)
    expected = [(p, h) for p in range(len(items) // 2) for h in (0, 1)]
    if [(r["pid"], r["h"]) for r in items] != expected:
        raise SystemExit("items.json order is not pid x h")
    return items[:limit] if limit else items


def available_parts(items):
    """base always; v318 only if every item carries the four glyph paths (old items.json -> base only)."""
    out = ["base"]
    if all(all(k in r for k in KINDS["v318"]) for r in items):
        out.append("v318")
    return out


def out_path(args, name, part):
    return args.out / f"e11e-{name}{SUFFIX[part]}.npz"


def pending_parts(args, name, parts, logpath):
    todo = []
    for part in parts:
        if out_path(args, name, part).exists() and not args.force:
            log(f"skip {name} part {part} (exists)", logpath)
        else:
            todo.append(part)
    return todo


def image_prompt(processor):
    vocab = processor.tokenizer.get_vocab()
    if "<|vision_start|>" in vocab and "<|image_pad|>" in vocab:
        return QWEN_IMAGE
    boi = getattr(processor, "boi_token", None)
    if boi:
        return boi
    raise RuntimeError(f"no known image placeholder for {type(processor).__name__}")


def image_token_id(processor, model):
    """Id of the token that the processor repeats once per visual embedding. The model config is authoritative
    (in transformers 5 Gemma3Processor.image_token is the boi token, not the soft image token)."""
    for attr in ("image_token_id", "image_token_index"):
        if getattr(model.config, attr, None) is not None:
            return int(getattr(model.config, attr))
    tok = getattr(processor, "image_token", None)
    if tok is not None:
        return int(processor.tokenizer.convert_tokens_to_ids(tok))
    raise RuntimeError("image token id not found")


def keep_layers(n_entries):
    L = n_entries - 1
    return sorted({L // 4, L // 2, (3 * L) // 4, L})


def vision_mean(model, enc):
    """Mean of the vision tower output over its tokens (descriptive). Returns (vector or None, description)."""
    import torch
    kwargs = {"pixel_values": enc["pixel_values"]}
    if "image_grid_thw" in enc:
        kwargs["image_grid_thw"] = enc["image_grid_thw"]
    fn = getattr(model, "get_image_features", None) or getattr(model.model, "get_image_features")
    out = fn(**kwargs)
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        out = out.pooler_output
    elif hasattr(out, "last_hidden_state"):
        out = out.last_hidden_state
    if isinstance(out, (list, tuple)):
        out = torch.cat([o.reshape(-1, o.shape[-1]) for o in out], dim=0)
    out = out.reshape(-1, out.shape[-1]).float()
    return out.mean(0).cpu().numpy(), f"{type(out).__name__}{tuple(out.shape)}"


def save_npz(path, layers, items, meta, arrays):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, layers=np.array(layers), order=np.array(json.dumps([f"{r['pid']}|{r['h']}" for r in items])),
             meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def run_spec(name, base, args, items, logpath, parts):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    todo = pending_parts(args, name, parts, logpath)
    if not todo:
        return "skip"
    if not Path(base).exists():
        log(f"MISSING {name}: {base}", logpath)
        return "missing"
    t0 = time.time()
    dtype = {"bf16": torch.bfloat16, "float32": torch.float32, "fp16": torch.float16}[args.dtype]
    processor = AutoProcessor.from_pretrained(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=dtype, device_map=args.device).eval()
    tok = processor.tokenizer
    placeholder = image_prompt(processor)
    img_id = image_token_id(processor, model)
    n = len(items)
    kinds = [k for part in todo for k in KINDS[part]]
    with_text = "base" in todo
    res = {}
    vis = {k: [] for k in kinds}
    vis_note = {}
    counts = {f"{k}_{c}": [] for k in kinds for c in ("image_tokens", "tokens")}
    if with_text:
        counts["text_tokens"] = []
    state = {"layers": None}

    def ensure(hs):
        if state["layers"] is None:
            state["layers"] = keep_layers(len(hs))
            d = hs[0].shape[-1]
            if with_text:
                res["text_mean"] = np.zeros((len(state["layers"]), n, d), np.float32)
            for kind in kinds:
                res[f"{kind}_mean"] = np.zeros((len(state["layers"]), n, d), np.float32)
                res[f"{kind}_all"] = np.zeros((2, n, d), np.float32)
        elif len(hs) - 1 != state["layers"][-1]:
            raise RuntimeError(f"{name}: hidden_states count changed ({len(hs)})")

    with torch.no_grad():
        for j, rec in enumerate(items):
            if with_text:
                enc = tok(rec["text"], return_tensors="pt", add_special_tokens=True)
                ids = enc["input_ids"].to(args.device)
                special = tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True)
                keep = torch.tensor([s == 0 for s in special], device=args.device)
                o = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False)
                hs = o.hidden_states
                ensure(hs)
                for a, li in enumerate(state["layers"]):
                    res["text_mean"][a, j] = hs[li][0][keep].float().mean(0).cpu().numpy()
                counts["text_tokens"].append(int(keep.sum().item()))
            for kind in kinds:
                image = Image.open(args.inputs / rec[kind]).convert("RGB")
                enc = processor(text=[placeholder], images=[image], return_tensors="pt")
                enc = {k: v.to(args.device) for k, v in enc.items()}
                enc["pixel_values"] = enc["pixel_values"].to(dtype)
                ids = enc["input_ids"]
                mask = ids[0] == img_id
                if int(mask.sum()) == 0:
                    raise RuntimeError(f"{name}: no image tokens for {rec[kind]}")
                o = model(**enc, output_hidden_states=True, use_cache=False)
                hs = o.hidden_states
                ensure(hs)
                for a, li in enumerate(state["layers"]):
                    res[f"{kind}_mean"][a, j] = hs[li][0][mask].float().mean(0).cpu().numpy()
                for a, li in enumerate(((len(hs) - 1) // 2, len(hs) - 1)):        # mid and last
                    res[f"{kind}_all"][a, j] = hs[li][0].float().mean(0).cpu().numpy()
                counts[f"{kind}_image_tokens"].append(int(mask.sum().item()))
                counts[f"{kind}_tokens"].append(int(ids.shape[1]))
                if not args.no_vision and kind not in vis_note.get("failed", []):
                    try:
                        v, desc = vision_mean(model, enc)
                        vis[kind].append(v)
                        vis_note[kind] = desc
                    except Exception as exc:          # descriptive only
                        vis_note.setdefault("failed", []).append(kind)
                        vis_note[f"{kind}_error"] = f"{type(exc).__name__}: {exc}"[:300]
                        vis[kind] = []
            if j % 100 == 0:
                log(f"{name}: {j}/{n} parts={todo} ({time.time() - t0:.0f}s)", logpath)
    for kind in kinds:
        c = counts[f"{kind}_image_tokens"]
        if len(set(c)) != 1:
            log(f"{name}: WARNING {kind} image-token counts vary: {sorted(set(c))[:5]}", logpath)
    for k, v in res.items():
        if not np.isfinite(v).all():
            raise RuntimeError(f"{name}: non-finite {k}")
    layers = state["layers"]
    n_entries = layers[-1] + 1
    seconds = round(time.time() - t0, 1)
    for part in todo:
        pk = KINDS[part]
        keys = (["text_mean"] if part == "base" else []) + [f"{k}_{s}" for k in pk for s in ("mean", "all")]
        cnt = {k: v for k, v in counts.items() if (part == "base" and k == "text_tokens") or k.split("_")[0] in pk}
        meta = {"name": name, "part": part, "kinds": list(pk), "base": str(base), "model_class": type(model).__name__,
                "processor_class": type(processor).__name__, "n_layers": int(n_entries - 1), "layers_kept": layers,
                "all_layers_kept": [int((n_entries - 1) // 2), int(n_entries - 1)],
                "hidden_size": int(res[f"{pk[0]}_mean"].shape[2]),
                "image_placeholder": placeholder, "image_token_id": img_id, "dtype": args.dtype, "device": args.device,
                "token_counts": {k: {"min": int(min(v)), "max": int(max(v)), "mean": float(np.mean(v))}
                                 for k, v in cnt.items()},
                "vision": {k: v for k, v in vis_note.items() if k.split("_")[0] in pk or k == "failed"},
                "n_items": n, "parts_in_this_run": todo,
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "seconds_run_all_parts": seconds, "seconds": seconds,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        arrays = {k: res[k].astype(np.float16) for k in keys}
        for kind in pk:
            if len(vis[kind]) == n:
                arrays[f"{kind}_vis"] = np.stack(vis[kind]).astype(np.float16)
        path = out_path(args, name, part)
        save_npz(path, layers, items, meta, arrays)
        log(f"done {name} part {part}: L={meta['n_layers']} d={meta['hidden_size']} {path.stat().st_size / 1e6:.1f}MB "
            f"{seconds}s tokens={meta['token_counts']}", logpath)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "done:" + ",".join(todo)


def ensure_jepa(root, logpath):
    target = root / "models" / JEPA[0]
    if (target / "model.safetensors").exists() and (target / "config.json").exists():
        return target
    log(f"downloading {JEPA[1]} -> {target}", logpath)
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(JEPA[1], local_dir=str(target),
                          allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
    except Exception as exc:
        import subprocess
        log(f"snapshot_download failed ({exc!r}); trying `hf download`", logpath)
        subprocess.run(["hf", "download", JEPA[1], "config.json", "model.safetensors", "preprocessor_config.json",
                        "--local-dir", str(target)], check=True)
    return target


def run_jepa(name, base, args, items, logpath, parts):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    todo = pending_parts(args, name, parts, logpath)
    if not todo:
        return "skip"
    t0 = time.time()
    dtype = {"bf16": torch.bfloat16, "float32": torch.float32, "fp16": torch.float16}[args.dtype]
    proc = AutoImageProcessor.from_pretrained(base)
    model = AutoModel.from_pretrained(base, dtype=dtype).to(args.device).eval()
    if type(model).__name__ != "IJepaModel":
        raise RuntimeError(f"{name}: expected IJepaModel, got {type(model).__name__}")
    n = len(items)
    cfg = model.config
    for part in todo:
        feats = {k: [] for k in KINDS[part]}
        n_tokens = set()
        with torch.no_grad():
            for kind in KINDS[part]:
                for j0 in range(0, n, 32):
                    imgs = [Image.open(args.inputs / r[kind]).convert("RGB") for r in items[j0:j0 + 32]]
                    enc = proc(images=imgs, return_tensors="pt")
                    hs = model(pixel_values=enc["pixel_values"].to(args.device, dtype)).last_hidden_state
                    n_tokens.add(int(hs.shape[1]))
                    feats[kind].append(hs.float().mean(1).cpu().numpy())
        arrays = {f"{k}_mean": np.concatenate(v)[None].astype(np.float16) for k, v in feats.items()}
        for k, v in arrays.items():
            if not np.isfinite(v.astype(np.float32)).all():
                raise RuntimeError(f"{name}: non-finite {k}")
        meta = {"name": name, "part": part, "kinds": list(KINDS[part]), "base": str(base), "hf_id": JEPA[1],
                "model_class": type(model).__name__, "processor_class": type(proc).__name__,
                "n_layers": int(cfg.num_hidden_layers), "layers_kept": [int(cfg.num_hidden_layers)],
                "hidden_size": int(cfg.hidden_size),
                "pooling": "mean over patch tokens of last_hidden_state (no CLS in I-JEPA)",
                "patch_tokens": sorted(n_tokens), "image_size": int(cfg.image_size), "dtype": args.dtype, "n_items": n,
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "seconds": round(time.time() - t0, 1), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        save_npz(out_path(args, name, part), [cfg.num_hidden_layers], items, meta, arrays)
        log(f"done {name} part {part}: d={cfg.hidden_size} tokens={sorted(n_tokens)} {meta['seconds']}s", logpath)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "done:" + ",".join(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/workspace/t5"))
    ap.add_argument("--inputs", type=Path, default=None, help="default ROOT/e11e")
    ap.add_argument("--out", type=Path, default=None, help="default ROOT/e11")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--spec", nargs="*", default=None, help="name:/abs/model (replaces SPECS)")
    ap.add_argument("--parts", nargs="*", default=None, choices=tuple(KINDS),
                    help="default: every part the items support (base; v318 if items.json has the glyph keys)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "float32", "fp16"))
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke test)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--jepa", default=None, help="local I-JEPA directory (default ROOT/models/ijepa_vith14_1k, "
                    "downloaded if absent); 'none' skips I-JEPA")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait-for", nargs="*", default=[])
    args = ap.parse_args()
    args.inputs = args.inputs or args.root / "e11e"
    args.out = args.out or args.root / "e11"
    args.out.mkdir(parents=True, exist_ok=True)
    logpath = args.out / "e11e.log"
    for f in args.wait_for:
        p = Path(f) if Path(f).is_absolute() else args.root / f
        while not p.exists():
            time.sleep(30)
    try:
        import torchvision  # noqa: F401  (Qwen3-VL video processor and fast image processors need it)
    except ImportError:
        log("WARNING: torchvision missing -- Qwen3.5 processor and AutoImageProcessor (fast) will fail; "
            "pip install torchvision matching torch", logpath)
    items = load_items(args.inputs, args.limit)
    avail = available_parts(items)
    parts = [p for p in (args.parts or avail) if p in avail]
    missing = sorted(set(args.parts or []) - set(avail))
    if missing:
        log(f"WARNING: parts {missing} requested but items.json lacks their keys (unpack e11e-upload-v318.tar)", logpath)
    log(f"items={len(items)} parts={parts}", logpath)
    if args.spec:
        specs = [tuple(s.split(":", 1)) for s in args.spec]
    else:
        specs = [(n, str(args.root / "models" / b)) for n, b in SPECS]
    if args.only:
        specs = [s for s in specs if s[0] in set(args.only)]
    status = {}
    for name, base in specs:
        try:
            status[name] = run_spec(name, base, args, items, logpath, parts)
        except Exception as exc:
            status[name] = f"FAILED {type(exc).__name__}: {exc}"
            log(f"FAILED {name}: {exc!r}", logpath)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    if args.jepa != "none" and (not args.only or JEPA[0] in set(args.only)):     # after the multimodal LLMs
        try:
            base = Path(args.jepa) if args.jepa else ensure_jepa(args.root, logpath)
            status[JEPA[0]] = run_jepa(JEPA[0], base, args, items, logpath, parts)
        except Exception as exc:
            status[JEPA[0]] = f"FAILED {type(exc).__name__}: {exc}"
            log(f"FAILED {JEPA[0]}: {exc!r}", logpath)
    status_path = args.out / "E11E_STATUS.json"
    try:
        old = json.loads(status_path.read_text()) if status_path.exists() else {}
    except Exception:
        old = {}
    old.update({k: v for k, v in status.items()})
    old["last_run"] = {"parts": parts, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": status}
    status_path.write_text(json.dumps(old, indent=1))
    (args.out / "E11E_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    names = [s[0] for s in specs] + ([JEPA[0]] if args.jepa != "none" and (not args.only or JEPA[0] in set(args.only))
                                     else [])
    if "v318" in parts and all(out_path(args, nm, "v318").exists() for nm in names):
        (args.out / "E11E_V318_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    log(f"all done: {status}", logpath)


if __name__ == "__main__":
    main()
