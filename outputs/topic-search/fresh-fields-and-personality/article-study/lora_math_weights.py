"""Post hoc (2026-12-13): anatomy of the locally available LoRA weights. dW = (alpha / r) B A per adapted module.
Adapters: T5 2B real (Qwen3.5-2B, sha a2e9be29, identical to 2b-real-chk) and T5 2B relabel (same answers, item texts
permuted, plan v3.19), both r 16, alpha 32, all-linear; R3 (Qwen3-4B-Base, r 16, alpha 32, cohort-trained general adapter).
Per module: ||dW||_F, singular values (via QR of B and A^T, exact), effective rank exp(H(sigma^2 / sum sigma^2)),
top-1 energy share. Real vs relabel, same module: Frobenius cosine <dW1, dW2> / (||dW1|| ||dW2||) (exact via 16x16 Gram
products) and output-subspace overlap ||U1^T U2||_F^2 / 16 of the 16-dim left singular spaces (chance about 16 / d_out).
Summaries by depth (layer index) and by module type."""
import json, re
from collections import defaultdict
import numpy as np
from safetensors import safe_open
W = "/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work"
FILES = {"t5-2b-real": f"{W}/t5/adapters/2b-real-chk/adapter_model.safetensors", "t5-2b-relabel": f"{W}/t5/adapters/2b-relabel/adapter_model.safetensors", "r3-4b": f"{W}/r3/adapter/adapter_model.safetensors"}
SCALE = 32 / 16
def load(f):
    d = {}
    with safe_open(f, "np") as s:
        for k in s.keys():
            m = re.match(r".*layers\.(\d+)\.(.+)\.lora_([AB])\.weight", k)
            if m: d.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = s.get_tensor(k).astype(np.float64)
    return d
def svd_parts(A, B):
    Qb, Rb = np.linalg.qr(B); Qa, Ra = np.linalg.qr(A.T); u, s, vt = np.linalg.svd(Rb @ Ra.T); return SCALE * s, Qb @ u
ad = {n: load(f) for n, f in FILES.items()}; out = {"per_adapter": {}, "real_vs_relabel": {}}
for n, d in ad.items():
    rows = []
    for (L, mod), t in sorted(d.items()):
        s, _ = svd_parts(t["A"], t["B"]); p = s ** 2 / (s ** 2).sum(); rows.append({"layer": L, "module": mod, "fro": float(np.sqrt((s ** 2).sum())), "eff_rank": float(np.exp(-(p * np.log(p + 1e-300)).sum())), "top1": float(p[0]), "d_out": t["B"].shape[0]})
    nl = max(r["layer"] for r in rows) + 1; third = lambda L: ("early", "middle", "late")[min(2, 3 * L // nl)]
    by_mod, by_third = defaultdict(list), defaultdict(list)
    for r in rows: by_mod[r["module"].split(".")[-1]].append(r); by_third[third(r["layer"])].append(r)
    summ = lambda rs: {"n": len(rs), "fro_sq_share": float(sum(r["fro"] ** 2 for r in rs) / sum(r["fro"] ** 2 for r in rows)), "eff_rank_median": float(np.median([r["eff_rank"] for r in rs])), "top1_median": float(np.median([r["top1"] for r in rs]))}
    out["per_adapter"][n] = {"n_modules": len(rows), "n_layers": nl, "total_fro": float(np.sqrt(sum(r["fro"] ** 2 for r in rows))), "eff_rank_median": float(np.median([r["eff_rank"] for r in rows])),
                             "top1_median": float(np.median([r["top1"] for r in rows])), "by_module": {k: summ(v) for k, v in by_mod.items()}, "by_depth_third": {k: summ(v) for k, v in by_third.items()},
                             "fro_by_layer": [float(np.sqrt(sum(r["fro"] ** 2 for r in rows if r["layer"] == L))) for L in range(nl)]}
    print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["per_adapter"][n].items() if k in ("n_modules", "n_layers", "total_fro", "eff_rank_median", "top1_median")})
    print("  by module", {k: (round(v["fro_sq_share"], 3), round(v["eff_rank_median"], 2)) for k, v in out["per_adapter"][n]["by_module"].items()})
    print("  by depth ", {k: (round(v["fro_sq_share"], 3), round(v["eff_rank_median"], 2)) for k, v in out["per_adapter"][n]["by_depth_third"].items()})
a, b = ad["t5-2b-real"], ad["t5-2b-relabel"]; rows = []
for key in sorted(set(a) & set(b)):
    A1, B1, A2, B2 = a[key]["A"], a[key]["B"], b[key]["A"], b[key]["B"]
    ip = SCALE ** 2 * ((B1.T @ B2) * (A1 @ A2.T)).sum(); n1 = SCALE * np.sqrt(((B1.T @ B1) * (A1 @ A1.T)).sum()); n2 = SCALE * np.sqrt(((B2.T @ B2) * (A2 @ A2.T)).sum())
    _, U1 = svd_parts(A1, B1); _, U2 = svd_parts(A2, B2)
    rows.append({"layer": key[0], "module": key[1], "cos": float(ip / (n1 * n2)), "norm_ratio_relabel_over_real": float(n2 / n1), "overlap": float((U1.T @ U2) ** 2).sum() / 16 if False else float(((U1.T @ U2) ** 2).sum() / 16), "chance": 16 / B1.shape[0], "fro_diff_sq": float(n1 ** 2 + n2 ** 2 - 2 * ip)})
nl = max(r["layer"] for r in rows) + 1; third = lambda L: ("early", "middle", "late")[min(2, 3 * L // nl)]
agg = lambda rs: {"n": len(rs), "cos_median": float(np.median([r["cos"] for r in rs])), "overlap_median": float(np.median([r["overlap"] for r in rs])), "chance_median": float(np.median([r["chance"] for r in rs])),
                  "norm_ratio_median": float(np.median([r["norm_ratio_relabel_over_real"] for r in rs])), "diff_energy_share": float(sum(r["fro_diff_sq"] for r in rs) / sum(r["fro_diff_sq"] for r in rows))}
bm, bt = defaultdict(list), defaultdict(list)
for r in rows: bm[r["module"].split(".")[-1]].append(r); bt[third(r["layer"])].append(r)
out["real_vs_relabel"] = {"all": agg(rows), "by_module": {k: agg(v) for k, v in bm.items()}, "by_depth_third": {k: agg(v) for k, v in bt.items()}, "cos_by_layer": [float(np.median([r["cos"] for r in rows if r["layer"] == L])) for L in range(nl)]}
print("real vs relabel ALL", {k: round(v, 3) for k, v in out["real_vs_relabel"]["all"].items()})
for g in ("by_module", "by_depth_third"):
    print(" ", g, {k: (round(v["cos_median"], 3), round(v["overlap_median"], 3), round(v["diff_energy_share"], 3)) for k, v in out["real_vs_relabel"][g].items()})
print("  cos by layer", np.round(out["real_vs_relabel"]["cos_by_layer"], 2).tolist())
json.dump(out, open("lora-math-weights.json", "w"), indent=1)
