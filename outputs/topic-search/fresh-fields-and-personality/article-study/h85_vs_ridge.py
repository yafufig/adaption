"""Post hoc (2026-12-14): paired interval for H85's advantage against the political ridge proposed in review v4. Reproduces, for the same
40 pilot draws of v3.56 (default_rng(5657)), the two-parameter-repaired ensemble of gss_v356.run and the reviewer's ridge on the two
political scales (penalty by 5-fold CV pooled over items, review_v4_pilot_political.py), per test person; paired person bootstrap (5,000)."""
import json
import numpy as np, pandas as pd
import gss_v356 as V
b, g = V.b, V.g
z = np.load(b.W / "forecasts.npz"); A = V.all_inputs(); Y = V._targets(A.id.to_numpy()); J = len(V.ITEMS); K = [len(b.Q[x][1]) for x in V.ITEMS]
te, pi = np.arange(800), np.arange(800, 1200); tested = list(b.MODELS)
y = [Y[x].to_numpy() for x in V.ITEMS]; ok = [np.isfinite(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
E = [np.mean([z[f"{m}|{j}"].astype(float) for m in tested], 0) for j in range(J)]
Z = np.c_[(A.partyid.replace(7, 3).to_numpy() - 3) / 2, (A.polviews.to_numpy() - 4) / 1.5]
def brier_pp(F):
    L = np.zeros(800); n = np.zeros(800)
    for j in range(J): w = te[ok[j][te]]; L[w] += np.square(F[j][w] - OH[j][w]).sum(1); n[w] += 1
    return L / np.maximum(n, 1)
def repair_two(F, pil):
    Kc = Vv = 0.0
    for j in range(J):
        w = pil[ok[j][pil]]; DY = OH[j][w] - OH[j][w].mean(0); DF = F[j][w] - F[j][w].mean(0); Kc += (DF * DY).sum(1).mean(); Vv += (DF ** 2).sum(1).mean()
    lam = float(np.clip(Kc / Vv, 0, 1.5)); out = []
    for j in range(J):
        w = pil[ok[j][pil]]; lev = OH[j][w].mean(0); muT = F[j][te].mean(0); q = F[j].copy(); q[te] = muT + lam * (F[j][te] - muT) + (lev - F[j][w].mean(0)); q = np.clip(q, 1e-6, None); out.append(q / q.sum(1, keepdims=True))
    return out
def ridge2(pil):
    out = []; cv = np.zeros(6); lams = np.array([2, 8, 32, 128, 512, 1e9]); preds = []
    for j in range(J):
        w = pil[ok[j][pil]]; Yw = OH[j][w]; x = Z[w]; mu = x.mean(0); X0 = x - mu
        for k in range(5):
            h = np.arange(len(w)) % 5 == k; Xt, Yt = X0[~h], Yw[~h]
            for i, lam in enumerate(lams):
                co = np.linalg.solve(Xt.T @ Xt + lam * np.eye(2), Xt.T @ (Yt - Yt.mean(0))); q = np.maximum(X0[h] @ co + Yt.mean(0), 1e-6); q = q / q.sum(1, keepdims=True); cv[i] += ((q - Yw[h]) ** 2).sum() / len(w)
        preds.append((w, mu, X0, Yw))
    lam = lams[cv.argmin()]
    for w, mu, X0, Yw in preds:
        co = np.linalg.solve(X0.T @ X0 + lam * np.eye(2), X0.T @ (Yw - Yw.mean(0))); q = np.maximum((Z - mu) @ co + Yw.mean(0), 1e-6); out.append(q / q.sum(1, keepdims=True))
    return out
rng = np.random.default_rng(5657); draws = [np.sort(rng.choice(pi, 50, replace=False)) for _ in range(40)]
Le = np.zeros(800); Lr = np.zeros(800)
for pil in draws: Le += brier_pp(repair_two(E, pil)) / 40; Lr += brier_pp(ridge2(pil)) / 40
d = Le - Lr; rb = np.random.default_rng(42).integers(800, size=(5000, 800)); ci = np.quantile(d[rb].mean(1), [.025, .975])
out = {"ensemble_two_brier": float(Le.mean()), "political_ridge_brier": float(Lr.mean()), "diff": float(d.mean()), "ci95": ci.tolist()}
print(out); json.dump(out, open("h85-vs-ridge.json", "w"), indent=1)
