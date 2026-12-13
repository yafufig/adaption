"""Post hoc check of the adversarial review (2026-12-13). Level slopes in both directions with within-item centring (shares minus 1/K_j, so a
uniform forecaster has slope 0): a_fwd = slope of model level on observed level (the quantity called a in Sections 3.10-3.12, re-defined
without the 1/K floor) and a_cal = slope of observed level on model level (Mincer-Zarnowitz calibration slope; 1 = calibrated, a calibrated
forecaster with less information has a_fwd < 1 and a_cal = 1). Item-bootstrap 95 % CIs (2,000 resamples of items). Person level: b (answer on
forecast deviation, pooled) and the share of single models with b < 1. Usage: calib_direction.py BLOCK (v333 v344 v346 v351 v352 v341 v353 v355)"""
import json, sys
import numpy as np
blk = sys.argv[1]
if blk == "v355":
    import anes_v355 as M
    z = np.load(M.W / "forecasts.npz"); yt = M.test_targets(); items = []
    for j, v in enumerate(M.ITEMS):
        y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); Y = np.eye(K)[y[ok].astype(int) - 1]
        F = {m: z[f"{m}|{j}"].astype(float)[ok] for m in M.MODELS}; F["ensemble"] = np.mean([F[m] for m in M.MODELS], 0); items.append((Y, F))
else:
    src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; g = {"__name__": "x"}; sys.argv = ["x", blk]; exec(src, g); items = []
    for j in range(len(g["items"])):
        y = np.asarray(g["Yraw"][j], float); ok = np.isfinite(y) & (np.nan_to_num(y) >= 1); K = g["K"][j]; Y = np.eye(K)[y[ok].astype(int) - 1]
        items.append((Y, {nm: g["z"][f"{nm}|{j}"].astype(float)[ok] for nm in g["names"] if f"{nm}|{j}" in g["z"].files}))
names = [n for n in items[0][1] if n not in ("P1",)]
def lev(ix, nm):
    dy, df = [], []
    for i in ix:
        Y, F = items[i]; K = Y.shape[1]; dy.append(Y.mean(0) - 1 / K); df.append(F[nm].mean(0) - 1 / K)
    dy, df = np.concatenate(dy), np.concatenate(df); return float(dy @ df / (dy @ dy)), float(dy @ df / (df @ df))
def pers(nm):
    K_ = V = 0.0
    for Y, F in items:
        DY, DF = Y - Y.mean(0), F[nm] - F[nm].mean(0); K_ += (DF * DY).sum(1).mean(); V += (DF ** 2).sum(1).mean()
    return K_ / V
rng = np.random.default_rng(7); J = len(items); out = {"block": blk, "n_items": J, "models": {}}
for nm in names:
    af, ac = lev(range(J), nm); bs = np.array([lev(rng.integers(J, size=J), nm) for _ in range(2000)])
    out["models"][nm] = {"a_fwd": af, "a_fwd_ci": np.quantile(bs[:, 0], [.025, .975]).tolist(), "a_cal": ac, "a_cal_ci": np.quantile(bs[:, 1], [.025, .975]).tolist(), "b": pers(nm)}
json.dump(out, open(f"calib-direction-{blk}.json", "w"), indent=1)
sing = {k: v for k, v in out["models"].items() if k not in ("COH", "ensemble", "ensemble9", "mean4")}
ac = [v["a_cal"] for v in sing.values()]
print(f"{blk}: items {J} | a_fwd median {np.median([v['a_fwd'] for v in sing.values()]):.2f} | a_cal median {np.median(ac):.2f} range {min(ac):.2f}-{max(ac):.2f} | a_cal CI excludes 1: above {sum(v['a_cal_ci'][0] > 1 for v in sing.values())} below {sum(v['a_cal_ci'][1] < 1 for v in sing.values())} of {len(sing)} | b<1 {sum(v['b'] < 1 for v in sing.values())}/{len(sing)}")
