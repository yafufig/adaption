"""Exploratory (post hoc, 2026-12-13): do models flatten the overall level more than group differences? Per block and model, over items and
options (answer shares): marginal slope = slope of the model's overall share on the observed overall share, both centred at the uniform share
(1/K), i.e. how much of the distance from uniform the model reproduces; group slope = slope of the model's party x ideology cell means on the
observed cell means, both centred within item-option (cells with >= 15 answering test people), i.e. how much of the between-group difference it
reproduces. COH and P1 are references. Usage: group_vs_marginal.py v333|v344|v346|v351|v352|v341|v353"""
import json, sys
import numpy as np
blk = sys.argv[1]
src = open("tree_decomp.py").read().split("J = range(len(items))")[0]   # reuse the block loaders of tree_decomp.py verbatim
exec(src)
J = range(len(items)); ok = [np.isfinite(np.asarray(y, float)) & (np.nan_to_num(np.asarray(y, float)) >= 1) for y in Yraw]
OH = [np.eye(K[j])[np.nan_to_num(np.asarray(Yraw[j], float), nan=1).clip(1, K[j]).astype(int) - 1] for j in J]
def slopes(P):
    mx, my, gx, gy = [], [], [], []
    for j in J:
        r = ok[j]; Pj, Yj, c = P[j][r], OH[j][r], cell[r]; u = 1 / K[j]
        mx.extend(Yj.mean(0) - u); my.extend(Pj.mean(0) - u)
        cs = [k for k in np.unique(c) if (c == k).sum() >= 15]
        oc = np.array([Yj[c == k].mean(0) for k in cs]); pc = np.array([Pj[c == k].mean(0) for k in cs])
        gx.extend((oc - oc.mean(0)).ravel()); gy.extend((pc - pc.mean(0)).ravel())
    s = lambda x, y: float(np.dot(x, y) / np.dot(x, x))
    return {"marginal_slope": s(np.array(mx), np.array(my)), "group_slope": s(np.array(gx), np.array(gy))}
res = {"block": blk, "predictors": {}}
for nm in names:
    if f"{nm}|0" in z.files: res["predictors"][nm] = slopes([z[f"{nm}|{j}"].astype(float) for j in J])
json.dump(res, open(f"group-vs-marginal-{blk}.json", "w"), indent=1)
mods = [m for m in res["predictors"] if m not in ("COH", "P1", "ensemble9", "mean4")]
ms = [res["predictors"][m]["marginal_slope"] for m in mods]; gs = [res["predictors"][m]["group_slope"] for m in mods]
print(blk, "models: marginal slope median", round(np.median(ms), 2), "| group slope median", round(np.median(gs), 2), "| group > marginal for", sum(g > m for g, m in zip(gs, ms)), "/", len(mods),
      "| COH", {k: round(v, 2) for k, v in res["predictors"].get("COH", {}).items()})
