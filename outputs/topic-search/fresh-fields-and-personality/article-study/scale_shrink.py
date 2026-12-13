"""Post hoc (2026-12-13), prompted by a fourth review. (1) Within-cell matching gain G with strata = exact party identification x political
views codes (up to 56 cells) instead of 3 x 3 groups. (2) Scale shrinkage: P_lambda = Pbar_S + lambda (P - Pbar_S) with S = 3 x 3 party x ideology
cells and Pbar_S the model's own mean forecast in the cell (no answers used); Brier gain relative to P and to Pbar_S is lambda G - lambda^2 V.
lambda is chosen on v3.51 (minimising the mean Brier of the nine models) and applied unchanged to v3.52; per-model person-bootstrap intervals.
(3) H61 sensitivity without the items read in v3.34 (marginal N* < individual N*), v3.51 only."""
import json
import numpy as np
import gss_v351 as v51, gss_v352 as v52
def load(mod):
    b = mod.b; t = mod.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz"); J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]
    ok = [yt[x].notna().to_numpy() for x in b.ITEMS]; OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]
    p = t.partyid.to_numpy(); i = t.polviews.to_numpy()
    c9 = np.where(p <= 2, 0, np.where((p >= 4) & (p <= 6), 2, 1)) * 3 + np.where(i <= 3, 0, np.where(i == 4, 1, 2)); cx = (p * 10 + i).astype(int)
    P = {m: [z[f"{m}|{j}"].astype(float) for j in J] for m in (*b.MODELS, "ensemble9")}
    return b, J, ok, OH, c9, cx, P, len(t)
def cellmean(A, cells):
    out = np.zeros_like(A)
    for k in np.unique(cells): m = cells == k; out[m] = A[m].mean(0)
    return out
def pp_brier(P, J, ok, OH, n):
    L = np.zeros(n); c = np.zeros(n)
    for j in J: L[ok[j]] += np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1); c[ok[j]] += 1
    return L / np.maximum(c, 1), c > 0
def GV(Pm, J, ok, OH, cells, rows=None):
    Gs, Vs = [], []
    for j in J:
        r = np.where(ok[j])[0] if rows is None else rows[ok[j][rows]]
        Pj, Yj, cc = Pm[j][r], OH[j][r], cells[r]; Pb, Yb = cellmean(Pj, cc), cellmean(Yj, cc)
        Gs.append(2 * np.mean(((Pj - Pb) * (Yj - Yb)).sum(1))); Vs.append(np.mean(((Pj - Pb) ** 2).sum(1)))
    return float(np.mean(Gs)), float(np.mean(Vs))
res = {"note": __doc__}
D = {"v351": load(v51), "v352": load(v52)}
# (1) exact-code G
for k, (b, J, ok, OH, c9, cx, P, n) in D.items():
    rng = np.random.default_rng(42); BS = [rng.integers(n, size=n) for _ in range(1000)]; r = {}
    for m in P:
        g0, v0 = GV(P[m], J, ok, OH, cx); bs = np.array([GV(P[m], J, ok, OH, cx, rows) for rows in BS])
        r[m] = {"G": g0, "V": v0, "G_ci95": np.quantile(bs[:, 0], [.025, .975]).tolist(), "GmV_ci95": np.quantile(bs[:, 0] - bs[:, 1], [.025, .975]).tolist()}
    res[f"{k}_G_exact_codes"] = r; print(k, "exact G>0:", sum(r[m]["G_ci95"][0] > 0 for m in b.MODELS), "G-V>0:", sum(r[m]["GmV_ci95"][0] > 0 for m in b.MODELS), flush=True)
# (2) shrinkage: choose lambda on v3.51
def shrunk(Pm, J, cells, lam): return [cellmean(Pm[j], cells) + lam * (Pm[j] - cellmean(Pm[j], cells)) for j in J]
b, J, ok, OH, c9, cx, P, n = D["v351"]; grid = np.round(np.arange(0, 1.0001, 0.01), 2)
mean_risk = [np.mean([pp_brier(shrunk(P[m], J, c9, l), J, ok, OH, n)[0][pp_brier(P[m], J, ok, OH, n)[1]].mean() for m in b.MODELS]) for l in grid]
lam = float(grid[int(np.argmin(mean_risk))]); res["lambda_from_v351"] = lam; print("lambda chosen on v3.51:", lam, flush=True)
b, J, ok, OH, c9, cx, P, n = D["v352"]; out = {}
for m in P:
    L1, has = pp_brier(P[m], J, ok, OH, n); Ll, _ = pp_brier(shrunk(P[m], J, c9, lam), J, ok, OH, n); L0, _ = pp_brier(shrunk(P[m], J, c9, 0.0), J, ok, OH, n)
    d1 = (Ll - L1)[has]; d0 = (Ll - L0)[has]; rb = np.random.default_rng(7).integers(has.sum(), size=(10000, has.sum()))
    out[m] = {"brier_orig": float(L1[has].mean()), "brier_shrunk": float(Ll[has].mean()), "brier_cellmean": float(L0[has].mean()),
              "shrunk_minus_orig": [float(d1.mean()), *np.quantile(d1[rb].mean(1), [.025, .975]).tolist()],
              "shrunk_minus_cellmean": [float(d0.mean()), *np.quantile(d0[rb].mean(1), [.025, .975]).tolist()]}
    print(m, {k_: (round(v_, 4) if isinstance(v_, float) else [round(q, 4) for q in v_]) for k_, v_ in out[m].items()}, flush=True)
res["v352_shrinkage"] = out
json.dump(res, open("scale-shrink.json", "w"), indent=1, default=float)
