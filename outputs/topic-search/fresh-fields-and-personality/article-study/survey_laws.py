"""Post hoc (2026-12-13): two closed-form laws checked against survey-methods-*.json.
(1) Gap crossover. A per-item level offset is the same for Democrats and Republicans, so it cancels in the gap: the level-corrected gap estimate
    equals the model's own gap and its error e_m does not depend on n. The classical gap error, for a target that is the mean of the other 800 - n people, falls as
    k * sqrt(1/n + 1/(800 - n)) (finite-population law), k fitted at n = 50 only. Predicted crossover n_x solves k * sqrt(1/n + 1/(800-n)) = e_m;
    checked against where the empirical classical error at n = 100, 200 crosses e_m, and the law against the observed errors at n = 100, 200.
(2) PPI++ effective sample size. For a mean with N >> n unlabelled people and the optimal power-tuning weight, n_eff / n = 1 / (1 - rho^2),
    rho = corr(answer indicator, forecast) over people; predicted from the sealed forecasts per item-option and compared with the reported n_eff.
Usage: survey_laws.py v351|v352|v353"""
import json, sys
import numpy as np
blk = sys.argv[1]; S = json.load(open(f"survey-methods-{blk}.json"))["n"]
src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; g = {"__name__": "x"}; sys.argv = ["x", blk]; exec(src, g)
out = {"block": blk, "models": {}}
for m in [k for k in S["50"] if k != "MRP_err_pp"]:
    em = S["50"][m]["gap"]["err_pp"]["level"]; fp = lambda n: np.sqrt(1 / n + 1 / (800 - n)); k = S["50"][m]["gap"]["err_pp"]["classical"] / fp(50)
    grid = np.arange(10, 401); hit = grid[k * fp(grid) <= em]; nx = float(hit[0]) if len(hit) else float('inf')
    c100, c200 = S["100"][m]["gap"]["err_pp"]["classical"], S["200"][m]["gap"]["err_pp"]["classical"]
    emp = "<=100" if c100 <= em else ("100-200" if c200 <= em else ">200")
    # law 2
    r2 = []
    if f"{m}|0" in g["z"].files:
        for j in range(len(g["items"])):
            y = np.asarray(g["Yraw"][j], float); ok = np.isfinite(y) & (np.nan_to_num(y) >= 1); Y = np.eye(g["K"][j])[y[ok].astype(int) - 1]; F = g["z"][f"{m}|{j}"].astype(float)[ok]
            for c in range(Y.shape[1]):
                if Y[:, c].std() > 0 and F[:, c].std() > 0: r2.append(np.corrcoef(Y[:, c], F[:, c])[0, 1] ** 2)
    pred = float(np.mean(1 / (1 - np.array(r2)))) if r2 else None
    out["models"][m] = {"gap_level_err": em, "k": k, "n_cross_pred": nx, "classical_100": c100, "classical_200": c200, "empirical_cross": emp,
                        "ppi++_neff_ratio_obs": S["50"][m]["all"]["n_eff"]["PPI++"] / 50, "ppi++_neff_ratio_pred": pred,
                        "pred_classical_100": k * fp(100), "pred_classical_200": k * fp(200)}
cls = lambda x: '<=100' if x <= 100 else ('100-200' if x <= 200 else '>200')
for o in out['models'].values(): o['pred_cross_class'] = cls(o['n_cross_pred']); o['agree'] = o['pred_cross_class'] == o['empirical_cross']
json.dump(out, open(f"survey-laws-{blk}.json", "w"), indent=1)
for m, o in out["models"].items():
    print(f"{blk} {m[:24]:24s} n_x pred {o['n_cross_pred']:6.0f} emp {o['empirical_cross']:8s} | classical 100: pred {o['pred_classical_100']:.2f} obs {o['classical_100']:.2f}; 200: pred {o['pred_classical_200']:.2f} obs {o['classical_200']:.2f} | PPI++ n_eff/n obs {o['ppi++_neff_ratio_obs']:.3f} pred {o['ppi++_neff_ratio_pred'] or float('nan'):.3f}")
