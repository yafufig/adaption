"""Post hoc (2026-12-13): weight anatomy of all T5 adapters re-downloaded from Adaption (SHA-256 checked against the registry) plus 2B relabel.
For every pair of adapters on the same base model, per module: Frobenius cosine of dW = (alpha/r) B A, computed exactly through r x r Gram
products, <B1 A1, B2 A2>_F = tr((B1^T B2)(A2 A1^T)). Key contrasts per size: real vs rep (same data, another run: the run-to-run baseline),
real vs perm (paired vs within-key shuffled answers), real vs relabel (2B). Per adapter: ||dW||_F by depth third and module type, effective
rank. If cos(real, perm) is close to cos(real, rep), the person-pairing signal does not shape the weights beyond run-to-run noise; the
module-wise excess cos(real, rep) - cos(real, perm) locates where pairing lives. Also the energy share of the update that is common to
real and perm (projection) by depth."""
import json, re, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from safetensors import safe_open
WD = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/t5")
def load(f):
    cfg = json.load(open(Path(f).parent / "adapter_config.json")) if (Path(f).parent / "adapter_config.json").exists() else {"r": 16, "lora_alpha": 32}
    sc = cfg["lora_alpha"] / cfg["r"]; d = {}
    with safe_open(str(f), "np") as s:
        for k in s.keys():
            m = re.match(r".*layers\.(\d+)\.(.+)\.lora_([AB])\.weight", k)
            if m: d.setdefault((int(m.group(1)), m.group(2).split(".")[-1]), {})[m.group(3)] = s.get_tensor(k).astype(np.float64)
    return d, sc
def inner(x, y):
    (A1, B1, s1), (A2, B2, s2) = x, y; return s1 * s2 * float(np.trace((B1.T @ B2) @ (A2 @ A1.T)))
def erank(A, B, s):
    _, Rb = np.linalg.qr(B); _, Ra = np.linalg.qr(A.T); sv = s * np.linalg.svd(Rb @ Ra.T, compute_uv=False); p = sv ** 2 / (sv ** 2).sum(); return float(np.exp(-(p * np.log(p + 1e-300)).sum()))
names = sorted(p.name for p in (WD / "weights").iterdir() if (p / "adapter_model.safetensors").exists())
files = {n: WD / "weights" / n / "adapter_model.safetensors" for n in names}; files["2b-relabel"] = WD / "adapters/2b-relabel/adapter_model.safetensors"
size = lambda n: n.split("-")[0] if n.split("-")[0] in ("2b", "4b", "9b", "27b") else {"auto-9b": "9b", "bs-9b": "9b", "hp-9b": "9b", "bs-4b": "4b"}.get(n, n)
A = {}; out = {"adapters": {}, "pairs": {}}
for n, f in files.items():
    d, sc = load(f); A[n] = {k: (v["A"], v["B"], sc) for k, v in d.items() if "A" in v and "B" in v}
    L = max(k[0] for k in A[n]) + 1; third = lambda l: ["early", "middle", "late"][min(2, 3 * l // L)]
    nrm = {k: np.sqrt(max(inner(v, v), 0)) for k, v in A[n].items()}; tot = sum(x ** 2 for x in nrm.values())
    out["adapters"][n] = {"layers": L, "modules": len(nrm), "total_norm": float(np.sqrt(tot)),
        "energy_by_third": {t: float(sum(x ** 2 for k, x in nrm.items() if third(k[0]) == t) / tot) for t in ("early", "middle", "late")},
        "energy_by_type": {ty: float(sum(x ** 2 for k, x in nrm.items() if k[1] == ty) / tot) for ty in sorted({k[1] for k in nrm})},
        "median_effective_rank": float(np.median([erank(*v) for v in list(A[n].values())[::7]]))}
    print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["adapters"][n].items() if k != "energy_by_type"}, flush=True)
for a, b in combinations(sorted(A), 2):
    if size(a) != size(b): continue
    common = [k for k in A[a] if k in A[b] and A[a][k][0].shape[1] == A[b][k][0].shape[1] and A[a][k][1].shape[0] == A[b][k][1].shape[0]]
    if not common: continue
    L = max(k[0] for k in common) + 1; third = lambda l: ["early", "middle", "late"][min(2, 3 * l // L)]
    cos = {k: inner(A[a][k], A[b][k]) / np.sqrt(inner(A[a][k], A[a][k]) * inner(A[b][k], A[b][k])) for k in common}
    w = {k: np.sqrt(inner(A[a][k], A[a][k]) * inner(A[b][k], A[b][k])) for k in common}
    g = lambda ks: float(sum(cos[k] * w[k] for k in ks) / sum(w[k] for k in ks))
    out["pairs"][f"{a}|{b}"] = {"cos_weighted": g(common), "by_third": {t: g([k for k in common if third(k[0]) == t]) for t in ("early", "middle", "late")},
                               "by_type": {ty: g([k for k in common if k[1] == ty]) for ty in sorted({k[1] for k in common})}}
    p = out["pairs"][f"{a}|{b}"]; print(f"{a:10s} vs {b:10s} cos {p['cos_weighted']:.3f}  early {p['by_third']['early']:.3f} middle {p['by_third']['middle']:.3f} late {p['by_third']['late']:.3f}", flush=True)
ex = {}
for sz in ("4b", "9b"):
    g = lambda x, y: out["pairs"].get(f"{x}|{y}") or out["pairs"].get(f"{y}|{x}")
    rr, rp, pr = g(f"{sz}-real", f"{sz}-rep"), g(f"{sz}-perm", f"{sz}-real"), g(f"{sz}-perm", f"{sz}-rep")
    ex[sz] = {t: rr["by_third"][t] - (rp["by_third"][t] + pr["by_third"][t]) / 2 for t in ("early", "middle", "late")} | {"all": rr["cos_weighted"] - (rp["cos_weighted"] + pr["cos_weighted"]) / 2}
out["pairing_excess_over_run_noise"] = ex; print("pairing excess (cos real-rep minus mean of perm pairs):", {k: {q: round(v, 3) for q, v in d.items()} for k, d in ex.items()})
json.dump(out, open("lora-weights-all.json", "w"), indent=1)
