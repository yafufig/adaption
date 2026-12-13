"""Exploratory (post hoc, opened IPIP-NEO v3.54 data, 2026-12-13): what is a language model plus a tiny pilot worth? Pilot = n people answering all
60 target items (and the 60 history items); model + pilot = test forecasts + per-item offsets (empirical Bayes toward the global offset) from the
pilot. Rival with the same people: ridge regression of the 60 targets on the 60 history answers, penalty by 5-fold CV, fitted on N people, plus
the item means of those N people. Exchange rate: the N at which the ridge reaches the model + pilot. 40 draws per size; calibration pool 400."""
import json
import numpy as np
import ipipneo_v354 as V
z = np.load(V.W / "forecasts.npz"); te, ca = V.people(); Yt = V.targets("test").iloc[:, 1:].to_numpy(float); Yc = V.targets("cal").iloc[:, 1:].to_numpy(float)
Ht, Hc = te.iloc[:, 1:].to_numpy(float), ca.iloc[:, 1:].to_numpy(float); T = Yt.shape[1]; ev = lambda P: (P * np.arange(1, 6)).sum(-1); rng = np.random.default_rng(11)
def ridge(X, Y, Xt, alphas=(1, 3, 10, 30, 100, 300, 1000, 3000)):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc_ = X - mx, Y - my; n = len(X); f = np.arange(n) % 5; best, ba = None, None
    for a in alphas:
        e = 0
        for k in range(5):
            tr, va = f != k, f == k; A = Xc[tr]; b = np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ Yc_[tr]); e += ((Xc[va] @ b - Yc_[va]) ** 2).sum()
        if best is None or e < best: best, ba = e, a
    b = np.linalg.solve(Xc.T @ Xc + ba * np.eye(Xc.shape[1]), Xc.T @ Yc_); return (Xt - mx) @ b + my
def eb(R):
    mu = R.mean(0); g = mu.mean(); s2 = R.var(0, ddof=1).mean(); tau2 = max(mu.var() - s2 / len(R), 1e-6); w = tau2 / (tau2 + s2 / len(R)); return g + w * (mu - g)
curve = {}
for N in (10, 20, 50, 100, 200, 400):
    acc = []
    for s in range(40 if N < 400 else 1):
        ix = rng.choice(len(Yc), N, replace=False) if N < 400 else np.arange(400); acc.append(((ridge(Hc[ix], Yc[ix], Ht) - Yt) ** 2).mean())
    curve[N] = float(np.mean(acc)); print("ridge", N, round(curve[N], 4), flush=True)
def nstar(e):
    Ns = sorted(curve); B = [curve[n] for n in Ns]
    if e >= B[0]: return "<=10"
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= e <= b0 and b0 > b1: return round(float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1))))
    return ">=400"
out = {"ridge_curve": curve, "models": {}}
for m in (*V.MODELS, "ensemble9"):
    Et, Ec = ev(z[f"{m}|test"].astype(float)), ev(z[f"{m}|cal"].astype(float)); r = {"none": float(((Et - Yt) ** 2).mean()), "none_N*": nstar(float(((Et - Yt) ** 2).mean()))}
    for n in (10, 20, 50):
        acc = [((Et + eb((Yc - Ec)[ix]) - Yt) ** 2).mean() for ix in (rng.choice(len(Yc), n, replace=False) for _ in range(40))]
        r[f"pilot{n}"] = float(np.mean(acc)); r[f"pilot{n}_N*"] = nstar(r[f"pilot{n}"])
    out["models"][m] = r; print(f"{m:34s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(out, open("pilot-worth-ipipneo.json", "w"), indent=1)
