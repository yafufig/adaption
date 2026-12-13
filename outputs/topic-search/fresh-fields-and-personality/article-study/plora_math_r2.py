"""Post hoc (2026-12-13), opened IPIP-4: reader-model parameters of the R2 rerun adapters (Qwen3-0.6B) - pooled global adapter, personal adapter
trained on the real history, and personal adapter trained on a within-key shuffled history - against the tuned ridge of the same run.
beta = slope of D_F on D_ridge, b = calibration slope, noise share = Var(eta)/Var(D_F), spread = mean D_F^2."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from adapter_identity_ipip import load_ipip
W = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work")
_, test, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800); Y = test[:, 20:30].astype(float); DY = Y - Y.mean(0)
d = np.load(W / "ipip4/r2-rerun-ipip4-qwen3-0.6b.npy", allow_pickle=True).item(); out = {}
for h, f in enumerate(d["test_forecasts"]):
    DR = f["ridge"] - f["ridge"].mean(0); res = {}
    for k in ("pooled", "personal", "shuffled", "ridge"):
        F = f[k]; DF = F - F.mean(0); V = (DF ** 2).sum()
        if V < 1e-9: res[k] = {"spread": 0.0, "mse": float(((F - Y) ** 2).mean())}; continue
        beta = (DF * DR).sum() / (DR ** 2).sum(); eta = DF - beta * DR
        res[k] = {"mse": float(((F - Y) ** 2).mean()), "spread": float(V / DF.size), "beta": float(beta), "b": float((DF * DY).sum() / V), "noise_share": float((eta ** 2).sum() / V),
                  "level_err": float(((F.mean(0) - Y.mean(0)) ** 2).mean())}
    out[f"history_{h}"] = res
json.dump(out, open("plora-math-r2.json", "w"), indent=1)
for h, r in out.items(): print(h, {k: {q: round(w, 3) for q, w in v.items()} for k, v in r.items()})
