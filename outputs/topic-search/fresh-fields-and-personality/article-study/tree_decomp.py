"""Unified two-tree re-analysis (post hoc, 2026-12-13) of the stored sealed forecasts of every opinion block, one block per process.
For each predictor (each model, ensemble, the full-cohort regression COH and the cohort marginals P1):
  brier      mean Brier score over items (test people who answered);
  level      share of the Brier score removed by an oracle per-item level fix (shift the predictor's mean forecast per item to the observed answer
             distribution, clip, renormalise): the error that sits at the root of the person tree;
  gap        total-variation error of the Democrat-minus-Republican difference (structure between groups), and 1 - gap/gap(P1) as structure skill;
  G, V       within party x ideology (3 x 3) cells, matching gain and forecast spread; G - V is the gain of individual forecasts over the cell mean.
Usage: tree_decomp.py v333|v344|v346|v351|v352|v341|v353 -> tree-decomp-<block>.json"""
import json, sys
import numpy as np
blk = sys.argv[1]
def gss_cells(t):
    p = t.partyid.to_numpy(); i = t.polviews.to_numpy(); dem, rep = p <= 2, (p >= 4) & (p <= 6)
    return dem, rep, np.where(dem, 0, np.where(rep, 2, 1)) * 3 + np.where(i <= 3, 0, np.where(i == 4, 1, 2))
def anes_cells(t):
    p = t.V241227x.to_numpy(); i = t.V241177.to_numpy(); dem, rep = p <= 3, p >= 5
    return dem, rep, np.where(dem, 0, np.where(rep, 2, 1)) * 3 + np.where(i <= 3, 0, np.where((i >= 5) & (i <= 7), 2, 1))
if blk in ("v333", "v344"):
    if blk == "v344": import gss_v344 as v4; g = v4.g
    else: import gss_v333 as g
    z = np.load(g.W / "forecasts.npz"); t = g.test_inputs(); assert (z["ids"] == t.id.to_numpy()).all()
    d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[t.id.to_numpy()]; items = g.TARGETS; K = [len(g.Q[v][1]) for v in items]
    Yraw = [d24[v].to_numpy() for v in items]; names = list(g.MODELS) + (["ensemble9"] if blk == "v344" else []) + ["COH", "P1"]; dem, rep, cell = gss_cells(t)
elif blk == "v346":
    import gss_v346 as b
    z = np.load(b.W / "forecasts.npz"); t = b.test_inputs(); yt = b.test_targets(); assert (yt.id.to_numpy() == z["ids"]).all(); items = b.ITEMS; K = [len(b.Q[v][1]) for v in items]
    Yraw = [yt[v].to_numpy() for v in items]; names = list(b.MODELS) + ["mean4", "COH", "P1"]; dem, rep, cell = gss_cells(t)
elif blk in ("v351", "v352"):
    M = __import__("gss_v351" if blk == "v351" else "gss_v352"); b = M.b
    z = np.load(b.W / "forecasts.npz"); t = M.test_inputs(); yt = b.test_targets(); assert (yt.id.to_numpy() == z["ids"]).all(); items = b.ITEMS; K = [len(b.Q[v][1]) for v in items]
    Yraw = [yt[v].to_numpy() for v in items]; names = list(b.MODELS) + ["ensemble9", "COH", "P1"]; dem, rep, cell = gss_cells(t)
elif blk == "v341":
    import anes_v341 as a
    z = np.load(a.W / "forecasts.npz"); t = a.test_inputs(); yt = a.test_targets(); items = list(a.TARGETS); K = [len(o) for _, o in a.TARGETS.values()]
    Yraw = [yt[v].to_numpy() for v in items]; names = list(a.NINE) + ["ensemble9", "COH", "P1"]; dem, rep, cell = anes_cells(t)
elif blk == "v353":
    import anes_v353 as M, anes_v341 as a
    z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); items = M.ITEMS; K = [len(M.Q[v][1]) for v in items]
    Yraw = [yt[v].to_numpy() for v in items]; names = list(M.MODELS) + ["ensemble9", "P1"]; dem, rep, cell = anes_cells(t)
J = range(len(items)); ok = [np.isfinite(np.asarray(y, float)) & (np.nan_to_num(np.asarray(y, float)) >= 1) for y in Yraw]
OH = [np.eye(K[j])[np.nan_to_num(np.asarray(Yraw[j], float), nan=1).clip(1, K[j]).astype(int) - 1] for j in J]
def cm(A, rows):
    o = np.zeros_like(A); c = cell[rows]
    for k in np.unique(c): w = c == k; o[w] = A[w].mean(0)
    return o
def metrics(P):
    br, brl, Gs, Vs, gaps, gap1 = [], [], [], [], [], []
    for j in J:
        r = ok[j]; Pj, Yj = P[j][r], OH[j][r]
        br.append(np.square(Pj - Yj).sum(1).mean())
        q = np.clip(Pj + (Yj.mean(0) - Pj.mean(0)), 1e-6, None); q /= q.sum(1, keepdims=True); brl.append(np.square(q - Yj).sum(1).mean())
        rows = np.where(r)[0]; Pb, Yb = cm(Pj, rows), cm(Yj, rows); Gs.append(2 * np.mean(((Pj - Pb) * (Yj - Yb)).sum(1))); Vs.append(np.mean(((Pj - Pb) ** 2).sum(1)))
        dr, rr = dem[r], rep[r]; obs = Yj[dr].mean(0) - Yj[rr].mean(0); gaps.append(0.5 * np.abs((Pj[dr].mean(0) - Pj[rr].mean(0)) - obs).sum()); gap1.append(0.5 * np.abs(obs).sum())
    B, BL = float(np.mean(br)), float(np.mean(brl))
    return {"brier": B, "level_share": (B - BL) / B, "gap_tv": float(np.mean(gaps)), "structure_skill": 1 - float(np.mean(gaps)) / float(np.mean(gap1)), "G": float(np.mean(Gs)), "V": float(np.mean(Vs)), "G_minus_V": float(np.mean(Gs) - np.mean(Vs))}
res = {"note": __doc__, "block": blk, "n_items": len(items), "n_test": int(len(t)), "predictors": {}}
for nm in names:
    if f"{nm}|0" not in z.files: continue
    res["predictors"][nm] = metrics([z[f"{nm}|{j}"].astype(float) for j in J])
json.dump(res, open(f"tree-decomp-{blk}.json", "w"), indent=1)
for nm, r in res["predictors"].items(): print(blk, f"{nm:34s}", {k: round(v, 3) for k, v in r.items()})
