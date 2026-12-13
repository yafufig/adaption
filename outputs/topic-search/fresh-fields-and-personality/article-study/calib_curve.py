"""Exploratory (post hoc, opened data, 2026-12-13): can a model's item-level bias on an UNSEEN item be predicted from a calibration curve learned
on OTHER items? IPIP-NEO v3.54: per target item i, bias_i = mean(answer) - mean(forecast) on N calibration people. Leave-one-item-out:
fit bias_j = a + b * fbar_j (+ c * reverse_j) on the other items j (from the same N people), predict bias_i, correct the test forecasts of item i.
Compare with no correction, the global offset and the item's own offset (oracle-ish, needs answers on the item)."""
import json, sys
import numpy as np
import ipipneo_v354 as V
z = np.load(V.W / "forecasts.npz"); te, ca = V.people(); Yt = V.targets("test").iloc[:, 1:].to_numpy(float); Yc = V.targets("cal").iloc[:, 1:].to_numpy(float)
T = len(V.TGT); rev = V.TGT["rev"].to_numpy().astype(float); ev = lambda P: (P * np.arange(1, 6)).sum(-1)
def fit_pred(x, y, xi, Xextra=None, xei=None):
    X = np.column_stack([np.ones_like(x), x] + ([Xextra] if Xextra is not None else [])); b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b[0] + b[1] * xi + (b[2] * xei if Xextra is not None else 0)
rng = np.random.default_rng(1); out = {}
for m in (*V.MODELS, "ensemble9"):
    Et, Ec = ev(z[f"{m}|test"].astype(float)), ev(z[f"{m}|cal"].astype(float)); res = {}
    for N in (50, 100, 200):
        acc = {k: [] for k in ("none", "global", "curve", "curve_rev", "own_item")}
        for s in range(40):
            ix = rng.choice(len(ca), N, replace=False); bias = (Yc[ix] - Ec[ix]).mean(0); fbar = Ec[ix].mean(0)
            corr = {"none": np.zeros(T), "own_item": bias}
            corr["global"] = np.array([bias[np.arange(T) != i].mean() for i in range(T)])
            corr["curve"] = np.array([fit_pred(fbar[np.arange(T) != i], bias[np.arange(T) != i], fbar[i]) for i in range(T)])
            corr["curve_rev"] = np.array([fit_pred(fbar[np.arange(T) != i], bias[np.arange(T) != i], fbar[i], rev[np.arange(T) != i], rev[i]) for i in range(T)])
            for k, c in corr.items(): acc[k].append(((Et + c - Yt) ** 2).mean())
        res[N] = {k: float(np.mean(v)) for k, v in acc.items()}
    out[m] = res; r = res[100]; print(f"{m:34s}", {k: round(v, 4) for k, v in r.items()}, "share of own-item gain captured by curve_rev:", round((r["none"] - r["curve_rev"]) / max(r["none"] - r["own_item"], 1e-9), 2), flush=True)
json.dump(out, open("calib-curve-ipipneo.json", "w"), indent=1)
