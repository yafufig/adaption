"""Post hoc (2026-12-13), opened IPIP-4 only: causal layer ablation of the T5 2B adapters. The base model Qwen3.5-2B (public, the
adapters' base) is loaded fresh for each configuration and the LoRA update dW = (alpha/r) B A is added (merged, as in
adapter_identity_t5.Scorer) only in the selected decoder layers: all, early third (0-7), middle (8-15), late (16-23), all but early,
all but late, none (base). Digit probabilities for the first N IPIP-4 test people, both histories, real + 4 within-key shuffles,
10 targets, with the prompt, chat rendering and digit scoring of adapter_identity_t5.py. Writes work/t5/ablation/probs-<adapter>-<config>.npz.
Usage: lora_ablation_run.py ADAPTER CONFIG N   (CONFIG in all,early,middle,late,no_early,no_late,base)"""
import json, re, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).parent))
import adapter_identity_t5 as T
ROOT = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff"); import os; BASE = ROOT / "work/t5/ablation" / os.environ.get("ABL_BASE", "Qwen3.5-2B"); OUT = ROOT / "work/t5/ablation"
adapter, config, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
NL = json.load(open(BASE / "config.json")).get("text_config", {}).get("num_hidden_layers") or json.load(open(BASE / "config.json"))["num_hidden_layers"]; t1, t2 = NL // 3, 2 * NL // 3
LAYERS = {"all": range(NL), "early": range(0, t1), "middle": range(t1, t2), "late": range(t2, NL), "no_early": range(t1, NL), "no_late": range(0, t2), "base": range(0)}[config]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
import os; sc = T.Scorer(str(BASE), None, dev, dtype=os.environ.get("ABL_DTYPE", "bfloat16"))
if config != "base":
    f = ROOT / "work/t5/weights" / adapter / "adapter_model.safetensors"; cfg = json.load(open(f.parent / "adapter_config.json")); s = cfg["lora_alpha"] / cfg["r"]
    mods = dict(sc.model.named_modules()); parts = {}
    with safe_open(str(f), "pt") as st:
        for k in st.keys():
            m = re.match(r".*?(layers\.(\d+)\..+)\.lora_([AB])\.weight", k)
            if m and int(m.group(2)) in LAYERS: parts.setdefault(m.group(1), {})[m.group(3)] = st.get_tensor(k).float()
    done = 0
    with torch.no_grad():
        for suffix, ab in parts.items():
            name = [n for n in mods if n.endswith(suffix) and "visual" not in n]; assert len(name) == 1, (suffix, name[:3])
            W = mods[name[0]].weight; W.copy_((W.float() + s * (ab["B"].to(W.device) @ ab["A"].to(W.device))).to(W.dtype)); done += 1
    print("merged modules", done, flush=True)
data = np.load(ROOT / "work/t5/inputs.npz", allow_pickle=True); statements = list(data["statements"]); hcols = [list(c) for c in data["history_cols"]]
shown = data["shown_test4"][:N]
sc.validate_cache(T.texts(statements, hcols[0], shown[0, 0][:1]), "chat")
probs = np.zeros((N, 2, 5, 10, 5), np.float32); mass = np.zeros((N, 2, 5, 10), np.float32); t0 = time.time()
for p in range(N):
    for h, cols in enumerate(hcols):
        k = 1 if os.environ.get("ABL_REAL_ONLY") else 5; q = np.exp(sc.score(T.texts(statements, cols, shown[p, h][:k]), "chat")); mass[p, h, :k] = q.sum(-1); probs[p, h, :k] = q / q.sum(-1, keepdims=True)
    if p % 25 == 0: print(adapter, config, p, f"{time.time() - t0:.0f}s", flush=True)
np.savez_compressed(OUT / f"probs-{adapter}-{config}{'-real' if os.environ.get('ABL_REAL_ONLY') else ''}.npz", test4=probs, mass_test4=mass)
print("done", adapter, config, N, f"{time.time() - t0:.0f}s mass {mass.mean():.4f}", flush=True)
