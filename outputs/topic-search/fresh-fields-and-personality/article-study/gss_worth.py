"""Post hoc (after v3.33 run): exchange rate N* on GSS 2024 (six v3.33 targets) for the four v3.33 models."""
import json
import numpy as np
import gss_v333 as g
d, lab = g.load([2021, 2022]); t = g.test_inputs(); z = np.load(g.W / "forecasts.npz"); ids = z["ids"]
d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[ids]; t = t.set_index("id").loc[ids].reset_index()
K = [len(g.Q[v][1]) for v in g.TARGETS]; Y = [d24[v].to_numpy().astype(int) for v in g.TARGETS]; Xc, Xt = g.onehot(d), g.onehot(t)
def brier(P): return float(np.mean([np.square(P[j] - np.eye(K[j])[Y[j] - 1]).sum(1).mean() for j in range(len(K))]))
rng = np.random.default_rng(3434); curve = {}
for N in (20, 50, 100, 200, 400, 800, 1600):
    acc = [[] for _ in K]
    for s in range(50):
        ix = rng.choice(len(d), N, replace=False)
        for j, v in enumerate(g.TARGETS):
            y = d[v].to_numpy().astype(int)[ix]
            marg = np.tile(np.bincount(y, minlength=K[j] + 1)[1:] / N, (len(t), 1))
            try: acc[j].append(marg if len(np.unique(y)) < 2 else g.coh_fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: acc[j].append(marg)  # a CV fold with one class at small N
    curve[N] = brier([np.mean(a, 0) for a in acc]); print(N, curve[N], flush=True)
curve[len(d)] = brier([z[f"COH|{j}"] for j in range(len(K))])
def nstar(b):
    Ns = sorted(curve); B = [curve[n] for n in Ns]
    if b >= B[0]: return "<=20"
    if b <= min(B): return f">={Ns[-1]}"
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= b <= b0 and b0 > b1: return round(float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - b) / (b0 - b1))))
res = {"note": "post hoc, descriptive", "curve": curve, "models": {m: {"brier": brier([z[f"{m}|{j}"] for j in range(len(K))])} for m in g.MODELS}}
for m in res["models"]: res["models"][m]["N_star"] = nstar(res["models"][m]["brier"])
json.dump(res, open("gss-worth.json", "w"), indent=1); print(json.dumps(res["models"]))
