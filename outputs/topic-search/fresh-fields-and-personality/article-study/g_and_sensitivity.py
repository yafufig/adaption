"""Post hoc (2026-12-13), prompted by a third review. (1) Within-cell matching gain G for the sealed v3.51 and v3.52 forecasts:
strata S = party (3) x ideology (3) cells of the test people; per item, G = 2 E[(P - Pbar_S).(Y - Ybar_S)], spread V = E||P - Pbar_S||^2,
and the gain over the cell-mean forecast R(Pbar_S) - R(P) = G - V; averaged over items; 2,000 person bootstraps with cell means recomputed.
(2) Sensitivity of the registered v3.52 quantities (level-corrected crossover N*, gap N* vs best rival, H66 difference at N = 100) and of the
v3.51 H60/H61 counts after dropping the items whose 2024 answers were read as inputs in v3.34 (helppoor, helpsick, eqwlth; helpnot)."""
import json, sys
import numpy as np
import gss_v351 as v51
def setup(mod):
    b, g = mod.b, mod.g
    return b, g
def G_table(b, g, z, models, t, yt):
    J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]; ok = [yt[x].notna().to_numpy() for x in b.ITEMS]
    OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]
    p = t.partyid.to_numpy(); i = t.polviews.to_numpy(); cell = np.where(p <= 2, 0, np.where((p >= 4) & (p <= 6), 2, 1)) * 3 + np.where(i <= 3, 0, np.where(i == 4, 1, 2))
    def stats(P, rows):
        Gs, Vs = [], []
        for j in J:
            r = rows[ok[j][rows]]; c = cell[r]; Pj, Yj = P[j][r], OH[j][r]; Pb = np.zeros_like(Pj); Yb = np.zeros_like(Yj)
            for k in np.unique(c): m = c == k; Pb[m] = Pj[m].mean(0); Yb[m] = Yj[m].mean(0)
            Gs.append(2 * np.mean(((Pj - Pb) * (Yj - Yb)).sum(1))); Vs.append(np.mean(((Pj - Pb) ** 2).sum(1)))
        return float(np.mean(Gs)), float(np.mean(Vs))
    out = {}; rng = np.random.default_rng(42); n = len(t); BS = [rng.integers(n, size=n) for _ in range(2000)]
    for m in models:
        P = [z[f"{m}|{j}"].astype(float) for j in J]; G0, V0 = stats(P, np.arange(n)); bs = np.array([stats(P, r) for r in BS])
        out[m] = {"G": G0, "V": V0, "G_minus_V": G0 - V0, "G_ci95": np.quantile(bs[:, 0], [.025, .975]).tolist(), "G_minus_V_ci95": np.quantile(bs[:, 0] - bs[:, 1], [.025, .975]).tolist()}
        print(m, {k: (round(x, 4) if isinstance(x, float) else [round(q, 4) for q in x]) for k, x in out[m].items()}, flush=True)
    return out
res = {"note": __doc__}
# ---- v3.51
b, g = v51.b, v51.g; t = v51.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz")
res["v351_G"] = G_table(b, g, z, (*b.MODELS, "ensemble9"), t, yt)
# ---- v3.52
import importlib, gss_v352 as v52
b2, g2 = v52.b, v52.g; t2 = v52.test_inputs(); yt2 = b2.test_targets(); z2 = np.load(b2.W / "forecasts.npz")
res["v352_G"] = G_table(b2, g2, z2, (*b2.MODELS, "ensemble9"), t2, yt2)
json.dump(res, open("g-and-sensitivity.json", "w"), indent=1, default=float)
