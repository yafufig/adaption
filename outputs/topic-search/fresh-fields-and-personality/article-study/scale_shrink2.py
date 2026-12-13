"""Corrected version of scale_shrink.py (2026-12-13). scale_shrink.py imported gss_v351 and gss_v352 in one process; gss_v352 mutates the shared
gss_v351 module (items, folders, test draw), so its 'v3.51' half silently read v3.52 data: lambda was chosen and tested on v3.52, and the 'v3.51'
exact-code G repeated v3.52. Here each block runs in its own process.
Usage: scale_shrink2.py v351|v352 [LAMBDA] -> scale-shrink2-<block>.json. Without LAMBDA: exact-code G and the mean-risk curve over lambda.
With LAMBDA (chosen on the other block): per-model Brier differences with 10,000 person bootstraps, against the original and the cell-mean forecast."""
import json, sys
import numpy as np
blk = sys.argv[1]; LAM = float(sys.argv[2]) if len(sys.argv) > 2 else None
mod = __import__("gss_v351" if blk == "v351" else "gss_v352"); b = mod.b
t = mod.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz"); assert (z["ids"] == t.id.to_numpy()).all()
J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]; ok = [yt[x].notna().to_numpy() for x in b.ITEMS]
OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]; n = len(t)
p = t.partyid.to_numpy(); i = t.polviews.to_numpy()
c9 = np.where(p <= 2, 0, np.where((p >= 4) & (p <= 6), 2, 1)) * 3 + np.where(i <= 3, 0, np.where(i == 4, 1, 2)); cx = (p * 10 + i).astype(int)
P = {m: [z[f"{m}|{j}"].astype(float) for j in J] for m in (*b.MODELS, "ensemble9")}
def cm(A, cells):
    o = np.zeros_like(A)
    for k in np.unique(cells): w = cells == k; o[w] = A[w].mean(0)
    return o
def pp(Pm):
    L = np.zeros(n); c = np.zeros(n)
    for j in J: L[ok[j]] += np.square(Pm[j][ok[j]] - OH[j][ok[j]]).sum(1); c[ok[j]] += 1
    return L / np.maximum(c, 1), c > 0
def GV(Pm, cells, rows=None):
    Gs, Vs = [], []
    for j in J:
        r = np.where(ok[j])[0] if rows is None else rows[ok[j][rows]]; Pj, Yj, cc = Pm[j][r], OH[j][r], cells[r]; Pb, Yb = cm(Pj, cc), cm(Yj, cc)
        Gs.append(2 * np.mean(((Pj - Pb) * (Yj - Yb)).sum(1))); Vs.append(np.mean(((Pj - Pb) ** 2).sum(1)))
    return float(np.mean(Gs)), float(np.mean(Vs))
def shrunk(Pm, lam): return [cm(Pm[j], c9) + lam * (Pm[j] - cm(Pm[j], c9)) for j in J]
res = {"note": __doc__, "block": blk}
if LAM is None:
    rng = np.random.default_rng(42); BS = [rng.integers(n, size=n) for _ in range(1000)]; r = {}
    for m in P:
        g0, v0 = GV(P[m], cx); bs = np.array([GV(P[m], cx, rows) for rows in BS])
        r[m] = {"G": g0, "V": v0, "G_ci95": np.quantile(bs[:, 0], [.025, .975]).tolist(), "GmV_ci95": np.quantile(bs[:, 0] - bs[:, 1], [.025, .975]).tolist()}
    res["G_exact_codes"] = r
    grid = np.round(np.arange(0, 1.0001, 0.01), 2); has = pp(P[b.MODELS[0]])[1]
    risk = {float(l): float(np.mean([pp(shrunk(P[m], l))[0][has].mean() for m in b.MODELS])) for l in grid}
    res["mean_risk_by_lambda"] = risk; res["lambda_star"] = float(min(risk, key=risk.get))
    print(blk, "exact G>0:", sum(r[m]["G_ci95"][0] > 0 for m in b.MODELS), "G-V>0:", sum(r[m]["GmV_ci95"][0] > 0 for m in b.MODELS), "lambda*:", res["lambda_star"])
else:
    out = {}
    for m in P:
        L1, has = pp(P[m]); Ll, _ = pp(shrunk(P[m], LAM)); L0, _ = pp(shrunk(P[m], 0.0)); rb = np.random.default_rng(7).integers(has.sum(), size=(10000, has.sum()))
        d1, d0 = (Ll - L1)[has], (Ll - L0)[has]
        out[m] = {"vs_orig": [float(d1.mean()), *np.quantile(d1[rb].mean(1), [.025, .975]).tolist()], "vs_cellmean": [float(d0.mean()), *np.quantile(d0[rb].mean(1), [.025, .975]).tolist()]}
        print(m, {k: [round(x, 4) for x in v_] for k, v_ in out[m].items()})
    res["lambda_applied"] = LAM; res["shrinkage"] = out
json.dump(res, open(f"scale-shrink2-{blk}{'' if LAM is None else '-eval'}.json", "w"), indent=1, default=float)
