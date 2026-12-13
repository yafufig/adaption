"""Exploratory (post hoc, 2026-12-13): person-level dispersion against population-level compression, per sealed block and predictor.
Person level: answer one-hot (or expected value for IPIP-NEO) and forecast, both centred within item-option, i.e. after removing the population
level; calibration slope = slope of the centred answer on the centred forecast (> 1 timid, < 1 bold); dispersion = sd(centred forecast) /
(r * sd(centred answer)). Population level: slope of marginal share on observed share, centred at uniform (from group_vs_marginal logic).
Usage: dispersion_blocks.py v333|v344|v346|v351|v352|v341|v353|ipipneo"""
import json, sys
import numpy as np
blk = sys.argv[1]
def stats(pc, yc):
    r = float(np.corrcoef(pc, yc)[0, 1]); return {"r": r, "calib_slope": float((pc * yc).sum() / (pc ** 2).sum()), "dispersion": float(pc.std() / (r * yc.std())) if r > 0 else float("nan")}
res = {}
if blk == "ipipneo":
    import ipipneo_v354 as V
    z = np.load(V.W / "forecasts.npz"); Y = V.targets("test").iloc[:, 1:].to_numpy(float); ev = lambda P: (P * np.arange(1, 6)).sum(-1)
    for m in (*V.MODELS, "ensemble9"):
        if m == "gemma-4-26b-a4b-it": continue
        E = ev(z[f"{m}|test"].astype(float)); pc, yc = (E - E.mean(0)).ravel(), (Y - Y.mean(0)).ravel(); s = stats(pc, yc)
        s["pop_slope"] = float(np.polyfit(Y.mean(0) - 3, E.mean(0) - 3, 1)[0]); res[m] = s
else:
    src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; exec(src)
    J = range(len(items)); ok = [np.isfinite(np.asarray(y, float)) & (np.nan_to_num(np.asarray(y, float)) >= 1) for y in Yraw]
    OH = [np.eye(K[j])[np.nan_to_num(np.asarray(Yraw[j], float), nan=1).clip(1, K[j]).astype(int) - 1] for j in J]
    for nm in names:
        if f"{nm}|0" not in z.files: continue
        pcs, ycs, mx, my = [], [], [], []
        for j in J:
            r = ok[j]; P, Yj = z[f"{nm}|{j}"].astype(float)[r], OH[j][r]
            pcs.append((P - P.mean(0)).ravel()); ycs.append((Yj - Yj.mean(0)).ravel()); mx.extend(Yj.mean(0) - 1 / K[j]); my.extend(P.mean(0) - 1 / K[j])
        s = stats(np.concatenate(pcs), np.concatenate(ycs)); mx, my = np.array(mx), np.array(my); s["pop_slope"] = float(mx @ my / (mx @ mx)); res[nm] = s
json.dump(res, open(f"dispersion-{blk}.json", "w"), indent=1)
llm = {k: v for k, v in res.items() if k not in ("COH", "P1", "mean4") and not k.startswith("P")}
med = lambda key: round(float(np.nanmedian([v[key] for v in llm.values()])), 2)
print(f"{blk:8s} LMs: person calib slope {med('calib_slope')} (bold if <1), dispersion {med('dispersion')}, population slope {med('pop_slope')} | bold at person level: {sum(v['calib_slope'] < 1 for v in llm.values())}/{len(llm)} | COH:", {k: round(v, 2) for k, v in res.get('COH', {}).items()})
