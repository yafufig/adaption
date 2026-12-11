"""Post hoc (after v3.41 run): worth in people on ANES 2024. COH fitted on N cohort people (N grid, 50 subsamples), scored on the test people;
N* = log-linear interpolation of the N at which the COH curve reaches each model's Brier."""
import json
import numpy as np
import anes_v341 as a
c, t = a.cohort(), a.test_inputs(); yt = a.test_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; z = np.load(a.W / "forecasts.npz")
def brier(P, rows=slice(None)): return float(np.mean([np.square(P[j][rows] - np.eye(K[j])[Y[j][rows] - 1]).sum(1).mean() for j in range(7)]))
g = np.random.default_rng(4343); curve = {}
for N in (20, 50, 100, 200, 400, 600, 969):
    reps = 1 if N == 969 else 50; acc = [[] for _ in K]
    for s in range(reps):
        ix = np.arange(len(c)) if N == 969 else g.choice(len(c), N, replace=False)
        for j, v in enumerate(a.TARGETS):
            y = c[v].to_numpy().astype(int)[ix]
            if len(np.unique(y)) < 2: acc[j].append(np.tile(np.bincount(y, minlength=K[j] + 1)[1:] / N, (len(t), 1))); continue
            acc[j].append(a.coh_fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0) if N < 969 else (0.01, 0.03, 0.1, 0.3, 1.0))[0])
    P = [np.mean(x, 0) for x in acc]; curve[N] = {"all800": brier(P), "first200": brier(P, slice(0, 200))}; print(N, curve[N], flush=True)
def nstar(b, key):
    Ns = sorted(curve); B = [curve[n][key] for n in Ns]
    if b <= B[-1]: return ">=969"
    if b >= B[0]: return "<=20"
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= b <= b0: return round(float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - b) / (b0 - b1))))
res = {"note": "post hoc, descriptive", "curve": curve, "models": {}}
for m in (*a.NINE, "ensemble9"): b = brier([z[f"{m}|{j}"] for j in range(7)]); res["models"][m] = {"brier800": b, "N_star": nstar(b, "all800")}
web = json.load(open("anes-v341-results.json"))["gpt_web"]["brier"]; res["models"]["gpt-web"] = {"brier200": web, "N_star": nstar(web, "first200")}
json.dump(res, open("anes-worth.json", "w"), indent=1); print(json.dumps(res["models"], indent=0))
