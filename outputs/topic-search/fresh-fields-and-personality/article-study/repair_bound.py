"""Lower bound on the Brier-type risk after optimal separate rescaling of the population (item), group and individual components
of each model's forecast deviations: R_min = sum_l W_l (1 - rho_l^2) (orthogonal components, unconstrained real multipliers,
chosen with the answers known), against the cohort regression's actual risk sum_l [W_l (1 - rho_l^2) + V_l (1 - b_l)^2].
Also the bound with perfect group means (only the individual term left): W_I (1 - rho_I^2). From unify-levels-*.json."""
import json, glob, numpy as np
mse = lambda e: sum(e[l]["W"] * (1 - e[l]["rho"] ** 2) + e[l]["V"] * (1 - e[l]["b"]) ** 2 for l in "PGI")
rmin = lambda e: sum(e[l]["W"] * (1 - e[l]["rho"] ** 2) for l in "PGI")
out = {"blocks": {}}; allfr = []; n = coh_better = ionly = 0; per_level = {l: 0 for l in "PGI"}
for f in sorted(glob.glob("unify-levels-v3*.json")):
    d = json.load(open(f)); blk = f[13:-5]
    if "COH" not in d: continue
    coh = mse(d["COH"]); rows = {}
    for m, e in d.items():
        if m == "COH" or m.startswith(("ensemble", "mean")) or not isinstance(e, dict) or "P" not in e: continue
        o, r = mse(e), rmin(e); fr = (r - coh) / (o - coh) if o > coh else None
        lev = {l: (sum((e[k]["W"] * (1 - e[k]["rho"] ** 2) if k == l else e[k]["W"] * (1 - e[k]["rho"] ** 2) + e[k]["V"] * (1 - e[k]["b"]) ** 2) for k in "PGI") > coh) for l in "PGI"}
        rows[m] = {"risk": o, "risk_three_optimal": r, "risk_COH": coh, "COH_better": r > coh, "gap_remaining": fr, "bound_perfect_group_means": e["I"]["W"] * (1 - e["I"]["rho"] ** 2), "COH_better_than_that": e["I"]["W"] * (1 - e["I"]["rho"] ** 2) > coh, "COH_better_after_one_level": lev}
        n += 1; coh_better += r > coh; ionly += rows[m]["COH_better_than_that"]; allfr += [fr] if fr is not None else []
        for l in "PGI": per_level[l] += lev[l]
    out["blocks"][blk] = rows
out["summary"] = {"comparisons": n, "COH_better_than_three_optimal": coh_better, "median_gap_remaining": float(np.median(allfr)), "COH_better_than_perfect_group_means_bound": ionly, "COH_better_after_optimal_single_level": per_level}
json.dump(out, open("repair-bound.json", "w"), indent=1); print(out["summary"])
