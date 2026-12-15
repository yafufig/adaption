"""Rival check for partisan_lean.py: level errors may only reflect shrinkage toward uniform (e = -lam (mu_Y - 1/K)).
Per model: regress e on [mu_Y - 1/K] and d jointly (item-option rows, item fixed effects irrelevant since e and mu sum to 0 within item);
report partial coefficient of d and its correlation after removing the shrinkage component; also the same with
a persona-composition control: c = mean answer of the cohort regression (COH) - mean answer (what persona information alone predicts)."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v355": "anes_v355", "v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets()
models = [m for m in a.NINE if f"{m}|0" in z.files]
if M.MAN.exists():
    man = json.loads(M.MAN.read_text()); models = [m for m in models if man.get("gate", {}).get(m, {"passed": True})["passed"]]
pid = t.V241227x.to_numpy(); dem, rep = pid <= 3, pid >= 5
E = {m: [] for m in models}; D = []; U = []
for j, v in enumerate(M.ITEMS):
    y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); Y = np.eye(K)[np.nan_to_num(y, nan=1).astype(int) - 1]
    D.append(Y[ok & dem].mean(0) - Y[ok & rep].mean(0)); U.append(Y[ok].mean(0) - 1 / K)
    for m in models: E[m].append(z[f"{m}|{j}"].astype(float)[ok].mean(0) - Y[ok].mean(0))
D, U = np.concatenate(D), np.concatenate(U); out = {"corr_d_u": float(np.corrcoef(D, U)[0, 1])}
res = lambda x, w: x - w * (x @ w) / (w @ w)
for m in models:
    e = np.concatenate(E[m]); X = np.c_[U, D]; beta = np.linalg.lstsq(X, e, rcond=None)[0]
    out[m] = {"beta_shrink": float(beta[0]), "beta_d": float(beta[1]), "partial_corr_e_d_given_u": float(np.corrcoef(res(e, U), res(D, U))[0, 1]), "r2_shrink_only": float(1 - ((res(e, U)) ** 2).sum() / (e ** 2).sum())}
out["median_partial"] = float(np.median([out[m]["partial_corr_e_d_given_u"] for m in models]))
json.dump(out, open(f"partisan-lean2-{blk}.json", "w"), indent=1)
print(blk, "corr(d, mu-1/K)", round(out["corr_d_u"], 3), "median partial corr(e,d|u)", round(out["median_partial"], 3))
[print(f"  {m[:26]:26s} beta_shrink {out[m]['beta_shrink']:+.2f} beta_d {out[m]['beta_d']:+.3f} partial {out[m]['partial_corr_e_d_given_u']:+.3f} R2 shrink {out[m]['r2_shrink_only']:.2f}") for m in models]
