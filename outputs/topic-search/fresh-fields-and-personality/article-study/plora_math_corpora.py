"""Post hoc (2026-12-13): personal LoRA across corpora and base models, from saved aggregates only (no per-person forecasts exist locally
except IPIP-4). For every saved run with mse_by_history and personal_training_loss_by_history (rank 4, 35 personal steps):
  memorisation depth  dCE = initial - final personal training cross-entropy (nats per answer, mean of the two histories);
  noise cost          = MSE(personal) - MSE(pooled adapter), relative to MSE(pooled);
  pairing gain        = MSE(shuffled-history adapter) - MSE(personal);
  transferable info   = 0.5 ln(MSE_pooled / MSE_ridge), the information a tuned linear reader extracts from the history under a Gaussian approximation (nats; not an upper bound);
and a least-squares law noise_cost_rel = k * dCE across runs."""
import json, glob
import numpy as np
SRC = {"adapter-identity-ipip-test.json": ("IPIP-3/4 dev (ipip-test)", 20, 10, 2000), "adapter-identity-100np-test.json": ("100NP", 20, 10, 188),
       "adapter-identity-blind.json": (None, None, None, None), "adapter-identity-ipip-fresh-qwen3.json": ("IPIP fresh", 20, 10, 2000),
       "adapter-identity-ipip-fresh-qwen25.json": ("IPIP fresh", 20, 10, 2000), "adapter-identity-100np-qwen25.json": ("100NP", 20, 10, 188),
       "adapter-identity-wave2-100np.json": ("100NP retest", 20, 10, 188), "adapter-identity-wave2-hexaco.json": ("HEXACO retest", 32, 32, 208)}
DESIGN = {"twin": ("Twin BFI", 17.5, 9, 1655), "hexaco": ("HEXACO", 32, 32, 208)}
rows = []
def visit(obj, path, file):
    if isinstance(obj, dict):
        if "mse_by_history" in obj and ("personal_training_loss_by_history" in obj or "frozen_metrics" in path):
            rows.append((file, path, obj))
        for k, v in obj.items(): visit(v, path + [k], file)
for f, meta in SRC.items():
    visit(json.load(open(f)), [], f)
out = []
for f, path, o in rows:
    m = o["mse_by_history"]; tl = o.get("personal_training_loss_by_history")
    if not tl or not isinstance(m, list) or "personal" not in m[0]: continue
    model = next((p for p in path if p in ("qwen3-0.6b", "smollm2-135m", "qwen3", "smollm2")), None) or ("qwen2.5" if "qwen25" in f else "qwen3-0.6b")
    corpus = SRC[f][0] or DESIGN[next(p for p in path if p in DESIGN)][0]
    pooled = np.mean([h["pooled"] for h in m]); pers = np.mean([h["personal"] for h in m]); shuf = np.mean([h["shuffled"] for h in m]); ridge = np.mean([h["ridge"] for h in m])
    dce = float(np.mean([a - b for a, b in tl]))
    out.append({"file": f, "corpus": corpus, "model": model.replace("qwen3", "qwen3-0.6b").replace("-0.6b-0.6b", "-0.6b").replace("smollm2", "smollm2-135m").replace("-135m-135m", "-135m"),
                "dCE_nats": dce, "final_CE": float(np.mean([b for _, b in tl])), "mse_pooled": float(pooled), "mse_personal": float(pers), "mse_ridge": float(ridge),
                "noise_cost_rel": float((pers - pooled) / pooled), "pairing_gain": float(shuf - pers), "linear_info_nats": float(0.5 * np.log(pooled / ridge)),
                "personal_minus_ridge": float(pers - ridge)})
x = np.array([r["dCE_nats"] for r in out]); y = np.array([r["noise_cost_rel"] for r in out])
k = float((x @ y) / (x @ x)); r = float(np.corrcoef(x, y)[0, 1]); res = {"runs": out, "law_noise_cost_rel_eq_k_dCE": {"k": k, "corr": r, "n_runs": len(out)},
       "memorised_over_linear_info_median": float(np.median([o["dCE_nats"] / o["linear_info_nats"] for o in out]))}
json.dump(res, open("plora-math-corpora.json", "w"), indent=1)
for o in out: print(f"{o['corpus']:24s} {o['model']:14s} dCE {o['dCE_nats']:.2f} | noise cost {o['noise_cost_rel']:+.3f} | pairing {o['pairing_gain']:+.3f} | linear info {o['linear_info_nats']:.3f} nats | pers-ridge {o['personal_minus_ridge']:+.3f}")
print("law: noise_cost_rel = k dCE, k", round(k, 3), "corr", round(r, 2), "n", len(out), "| memorised/linear info median", round(res["memorised_over_linear_info_median"], 1))
